"""Masked RGB-D autoencoder: pretrain the pose network's encoder and feature pyramid on unlabeled tank video.

The pose network (fish_model.SkeletonNet) is a ConvNeXt encoder + top-down feature pyramid + three small heads. This module trains the
same encoder and pyramid, under a reconstruction head, to fill in blocks of a frame that were removed: the frame goes in as the usual
5 channels (RGB, depth in m, depth valid), a random half of the 40 x 40 blocks is blanked in all channels, and the network has to paint
back RGB and depth for the whole frame. Only RGB and depth are predicted (the valid mask follows from depth). No labels are used, so any
frame of any recording can be used, and held-out blocks of the labeled recordings are left out so the pose evaluation stays clean.

Fish are a few percent of the pixels and the tank is static, so a plain reconstruction loss would mostly learn the background. Each
recording gets a median background image and pixels that differ from it (the fish, bubbles, moving light) count `fg_weight` times more.

    ae = AENet(pretrained=True)                       # ImageNet-initialised encoder, new pyramid and reconstruction head
    train_ae(ae, train_ds, val_ds, run_dir, config, steps=20000)
    save_ae("rgbd_ae.pt", ae, config)
    model = build_model(arch, pretrained=True)        # the pose network, then:
    init_from_ae(model, "rgbd_ae.pt")                 # encoder + pyramid come from the autoencoder, the heads stay fresh

Needs the `train` dependency group (torch, timm); building frames from the recordings also needs pyzed.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, default_collate

from atlantic_salmon_cv import fishnet_data as fd
from atlantic_salmon_cv.fish_model import IMAGENET_MEAN, IMAGENET_STD, SkeletonNet

TRANSFER_PREFIXES = ("enc.", "lat.", "smooth.")      # the parts of the pose network the autoencoder trains


# ---- which frames ---------------------------------------------------------------------------------------------------------
def recording_source(svo, calibration, depth_mode) -> fd.Source:
    """A Source for a recording without labels (frames = {}), same key pattern as the labeled ones so cached frames are shared."""
    from atlantic_salmon_cv.zed_io import SvoReader
    r = SvoReader(Path(svo), calibration_file=calibration, depth_mode="NONE")
    try:
        k = r.calibration()["rectified"]["left"]
        return fd.Source(key=fd._safe(f"{Path(svo).stem}__{Path(calibration).stem if calibration else 'factory'}__{depth_mode}"), svo=Path(svo),
                         calibration=Path(calibration) if calibration else None, depth_mode=depth_mode,
                         K={n: float(k[n]) for n in ("fx", "fy", "cx", "cy")}, size=(r.width, r.height), fps=float(r.fps), frames={},
                         num_frames=r.num_frames)
    finally:
        r.close()


def all_recordings(sources: list[fd.Source], svo_dir=None) -> list[fd.Source]:
    """The labeled sources plus a label-free Source for every other recording in the same folder (same calibration and depth mode as
    the labeled ones). Sorted by recording."""
    ref = sources[0]
    have = {s.recording for s in sources}
    out = list(sources)
    for p in sorted(Path(svo_dir or ref.svo.parent).glob("*.svo2")):
        if p.stem not in have:
            out.append(recording_source(p, ref.calibration, ref.depth_mode))
    return sorted(out, key=lambda s: s.key)


def held_out_blocks(sources, val_samples, block=300) -> dict[str, set]:
    """recording -> the blocks of `block` frames that hold a held-out sample of the pose evaluation. The autoencoder never sees them."""
    out: dict[str, set] = {}
    for si, i in val_samples:
        out.setdefault(sources[si].recording, set()).add(i // block)
    return out


def select_frames(sources, held_out, every=15, block=300, offset=0) -> list[tuple[int, int]]:
    """(source index, frame) for every `every`-th frame of every recording, minus the held-out blocks."""
    out = []
    for si, s in enumerate(sources):
        n = s.num_frames or 0
        skip = held_out.get(s.recording, set())
        out += [(si, i) for i in range(offset, n, every) if (i // block) not in skip]
    return out


def build_ae_cache(sources, frames, scale=0.5, stride=4, root=None, log=print) -> list[tuple[int, int]]:
    """Decode the missing frames (RGB + neural depth, via fishnet_data.build_cache). Returns the frames that are usable."""
    by_src: dict[int, list[int]] = defaultdict(list)
    for si, i in frames:
        by_src[si].append(i)
    for si, idxs in by_src.items():
        st = fd.build_cache(sources[si], idxs, scale, stride, root, log=log)
        log(f"{sources[si].key}: {len(idxs)} frames | new {st['new']} (corrupted {st['bad']}), already cached {st['kept']}")
    return [(si, i) for si, i in frames if fd.frame_file(sources[si], i, root).exists()]


def estimate_backgrounds(sources, frames, root=None, n=48) -> dict[str, np.ndarray]:
    """recording -> median BGR image over `n` of its frames: the static tank. Pixels that differ from it are 'something moving'."""
    by_src: dict[int, list[int]] = defaultdict(list)
    for si, i in frames:
        by_src[si].append(i)
    bg = {}
    for si, idxs in by_src.items():
        pick = [idxs[k] for k in np.linspace(0, len(idxs) - 1, min(n, len(idxs))).astype(int)]
        imgs = [fd.read_cache_entry(fd.frame_file(sources[si], i, root))[0] for i in pick]
        bg[sources[si].recording] = np.median(np.stack(imgs), axis=0).astype(np.uint8)
    return bg


# ---- data -----------------------------------------------------------------------------------------------------------------
def one_thread(_=None) -> None:
    """DataLoader worker start-up: one OpenCV / torch thread per worker (the workers already run in parallel)."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


class AEFrames(Dataset):
    """One item per (source, frame). Items are small on purpose (uint8 RGB, int16 depth in mm, uint8 moving-pixel map, the grid of
    blanked blocks, the augmentation draws): moving float32 tensors between loader processes was the bottleneck. `prepare(batch,
    device)` turns a collated batch into what the network and the loss use, on the GPU:

        x    (B, 5, H, W)  the input: RGB normalised, depth in m, depth valid; blanked blocks are 0 in every channel
        tgt  (B, 4, H, W)  what it should become: RGB normalised, depth in m (the unblanked frame)
        vm   (B, 1, H, W)  where the camera had a depth value
        m    (B, 1, H, W)  1 on blanked pixels
        w    (B, 1, H, W)  how much each pixel counts: 1 + fg_weight where it differs from the recording's background

    aug=True: horizontal flip and brightness / contrast jitter. fixed_seed: the same masks and draws every time (for validation)."""

    def __init__(self, sources, frames, root=None, backgrounds=None, mean=IMAGENET_MEAN, std=IMAGENET_STD, patch=40, mask_ratio=0.5,
                 fg_weight=4.0, aug=True, fixed_seed: int | None = None):
        self.sources, self.frames, self.root, self.bg = sources, list(frames), root, backgrounds or {}
        self.mean, self.std, self.patch, self.ratio, self.fgw, self.aug, self.fixed_seed = mean, std, patch, mask_ratio, fg_weight, aug, fixed_seed

    def __len__(self):
        return len(self.frames)

    def moving(self, rgb, bg):
        """0..1 map of how far each pixel is from the background image (smoothed)."""
        d = cv2.GaussianBlur(np.abs(rgb.astype(np.float32) - bg.astype(np.float32)).mean(2), (0, 0), 3)
        return np.clip((d - 10.0) / 25.0, 0.0, 1.0)

    def block_grid(self, h, w, rng):
        """(gh, gw) uint8, 1 = blanked block; `mask_ratio` of the blocks."""
        gh, gw = -(-h // self.patch), -(-w // self.patch)
        flat = np.zeros(gh * gw, np.uint8)
        flat[rng.choice(gh * gw, int(round(self.ratio * gh * gw)), replace=False)] = 1
        return flat.reshape(gh, gw)

    def __getitem__(self, i):
        si, idx = self.frames[i]
        src = self.sources[si]
        rgb, depth, _ = fd.read_cache_entry(fd.frame_file(src, idx, self.root))                # BGR uint8, depth mm float32 (0 = hole)
        rng = np.random.default_rng() if self.fixed_seed is None else np.random.default_rng([self.fixed_seed, i])
        bg = self.bg.get(src.recording)
        fg = self.moving(rgb, bg) if bg is not None else np.zeros(rgb.shape[:2], np.float32)
        flip = bool(self.aug and rng.random() < 0.5)
        gain, bias = (float(rng.uniform(0.8, 1.2)), float(rng.uniform(-15, 15))) if self.aug else (1.0, 0.0)
        grid = self.block_grid(rgb.shape[0], rgb.shape[1], rng)
        return dict(rgb=torch.from_numpy(np.ascontiguousarray(rgb[..., ::-1].transpose(2, 0, 1))),
                    depth=torch.from_numpy(np.clip(depth, 0, 32767).astype(np.int16))[None],
                    fg=torch.from_numpy((fg * 255).astype(np.uint8))[None], grid=torch.from_numpy(grid)[None],
                    flip=torch.tensor(flip), gain=torch.tensor(gain, dtype=torch.float32), bias=torch.tensor(bias, dtype=torch.float32), idx=idx, src=si)

    def prepare(self, b, device) -> dict:
        rgb = b["rgb"].to(device, non_blocking=True).float()
        depth = b["depth"].to(device, non_blocking=True).float()
        fg = b["fg"].to(device, non_blocking=True).float() / 255.0
        flip = b["flip"].to(device).view(-1, 1, 1, 1)
        rgb = (rgb * b["gain"].to(device).view(-1, 1, 1, 1) + b["bias"].to(device).view(-1, 1, 1, 1)).clamp(0, 255)
        rgb, depth, fg = (torch.where(flip, t.flip(-1), t) for t in (rgb, depth, fg))
        mean = torch.tensor(self.mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(self.std, device=device).view(1, 3, 1, 1)
        valid = (depth > 0).float()
        x = torch.cat([(rgb / 255.0 - mean) / std, depth / 1000.0 * valid, valid], 1)
        H, W = x.shape[-2:]
        m = b["grid"].to(device).float().repeat_interleave(self.patch, 2).repeat_interleave(self.patch, 3)[:, :, :H, :W]
        return dict(x=x * (1 - m), tgt=x[:, :4], vm=valid, m=m, w=1.0 + self.fgw * fg, idx=b["idx"], src=b["src"])


# ---- model ----------------------------------------------------------------------------------------------------------------
class AENet(nn.Module):
    """The pose network's encoder and feature pyramid (a SkeletonNet, its heads unused) + a reconstruction head back to full
    resolution: 3x3 conv, 1x1 conv to 4 x 4 x 4 channels, pixel shuffle. Output: 4 channels (RGB normalised, depth m) per pixel."""

    def __init__(self, backbone="convnext_tiny", ch=128, in_chans=5, pretrained=True, stride=4, nk=6):
        super().__init__()
        self.base = SkeletonNet(backbone, ch, nk, in_chans, pretrained=pretrained)
        self.stride = stride
        self.recon = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, 4 * stride * stride, 1), nn.PixelShuffle(stride))

    def forward(self, x):
        return self.recon(self.base.features(x))

    def trained_state(self) -> dict:
        """Only what this module trains: encoder, pyramid, reconstruction head (the unused pose heads are left out)."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k.startswith(("base.enc.", "base.lat.", "base.smooth.", "recon."))}


def save_ae(path, model: AENet, config: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(state_dict=model.trained_state(), config=config), tmp)
    tmp.replace(path)


def init_from_ae(pose_model: SkeletonNet, path, log=print) -> int:
    """Copy the autoencoder's encoder and feature-pyramid weights into a pose network. The heads are not touched. Returns how many
    tensors were copied; raises if any shape differs (a different backbone or input size of the stem)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    want = {k[len("base."):]: v for k, v in ck["state_dict"].items() if k.startswith("base.")}
    own = pose_model.state_dict()
    for k, v in want.items():
        if k not in own or own[k].shape != v.shape:
            raise ValueError(f"{k}: the autoencoder has {tuple(v.shape)}, the pose network {tuple(own[k].shape) if k in own else 'nothing'}")
    pose_model.load_state_dict(want, strict=False)
    log(f"copied {len(want)} tensors (encoder, feature pyramid) from {path}")
    return len(want)


# ---- loss and training ----------------------------------------------------------------------------------------------------
def ae_loss(pred, b, hidden_w=1.0, visible_w=0.1, depth_w=2.0):
    """Weighted L1. Blanked pixels count `hidden_w`, visible ones `visible_w`, times the moving-pixel weight b['w']; depth only where
    the camera had a value. -> (loss, parts)."""
    tgt, vm, m, w0 = b["tgt"], b["vm"], b["m"], b["w"]
    w = (hidden_w * m + visible_w * (1 - m)) * w0
    rgb = ((pred[:, :3].float() - tgt[:, :3]).abs().mean(1, keepdim=True) * w).sum() / w.sum().clamp_min(1e-6)
    wd = w * vm
    dep = ((pred[:, 3:].float() - tgt[:, 3:]).abs() * wd).sum() / wd.sum().clamp_min(1e-6)
    return rgb + depth_w * dep, dict(rgb=float(rgb.detach()), depth=float(dep.detach()))


def channels_last(x):
    return x.contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def eval_ae(model, loader, device, amp=True, prepare=None) -> dict:
    """Mean loss over `loader` (batches as AEFrames yields them; `prepare` = the dataset's .prepare)."""
    model.eval()
    acc, n = defaultdict(float), 0
    for b in loader:
        b = prepare(b, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp and device == "cuda"):
            out = model(b["x"])
        loss, parts = ae_loss(out, b)
        k = len(b["x"])
        acc["total"] += float(loss) * k
        for kk, v in parts.items():
            acc[kk] += v * k
        n += k
    return {k: v / max(n, 1) for k, v in acc.items()}


@torch.no_grad()
def recon_grid(model, ds, device, path, n=6, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> None:
    """Rows of: input with blanked blocks | reconstruction | original | depth reconstruction | depth original. Written as a JPEG."""
    model.eval()
    items = [ds[int(k)] for k in np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)]
    b = ds.prepare(default_collate(items), device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        out = model(b["x"]).float()
    mu, sd = np.asarray(mean, np.float32), np.asarray(std, np.float32)
    img = lambda t: np.clip(t[:3].permute(1, 2, 0).cpu().numpy() * sd + mu, 0, 1)
    dmax = float(max(b["tgt"][:, 3].max().item(), 1e-3))
    dep = lambda t: cv2.applyColorMap((np.clip(t[0].cpu().numpy() / dmax, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1] / 255.0
    rows = []
    for k in range(len(items)):
        rows.append(np.concatenate([img(b["x"][k]), img(out[k]), img(b["tgt"][k]), dep(out[k, 3:]), dep(b["tgt"][k, 3:])], axis=1))
    small = [cv2.resize((r * 255).astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for r in rows]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(small, axis=0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def train_ae(model: AENet, train_ds, val_ds, run_dir, config, *, steps, batch=16, lr_enc=1e-4, lr_new=4e-4, warmup=300, workers=8,
             eval_every=1000, ckpt_every=500, log_every=100, device="cuda", amp=True, seed=0, accum=1, log=print, stop_after=None, fast=True):
    """fast: cudnn autotuning and channels-last memory format on CUDA (about 8% faster). Train the autoencoder for `steps` optimiser steps (cosine schedule), resuming from run_dir/last.pt when it exists. Writes
    run_dir/ae.pt (the weights fish_model users need), last.pt, history.json and a reconstruction picture at every evaluation."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    use_fast = fast and device == "cuda"
    if use_fast:
        torch.backends.cudnn.benchmark = True
        model.to(memory_format=torch.channels_last)
    enc = list(model.base.enc.parameters())
    enc_ids = {id(p) for p in enc}
    new = [p for p in model.parameters() if id(p) not in enc_ids and p.requires_grad]
    opt = torch.optim.AdamW([dict(params=enc, lr=lr_enc), dict(params=new, lr=lr_new)], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) if s < warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))
    step, hist = 0, []
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, hist = ck["step"], ck["hist"]
        log(f"resumed {run_dir.name} at step {step}/{steps}")
    g = torch.Generator().manual_seed(seed + step)
    kw = dict(num_workers=workers, persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None, pin_memory=device == "cuda", worker_init_fn=one_thread if workers > 0 else None)
    loader = DataLoader(train_ds, batch_size=batch, shuffle=True, drop_last=True, generator=g, **kw)
    val_loader = DataLoader(val_ds, batch_size=batch, num_workers=min(workers, 4), worker_init_fn=one_thread if workers > 0 else None)

    def checkpoint():
        tmp = last.with_suffix(".tmp")
        torch.save(dict(state_dict=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, hist=hist, config=config), tmp)
        tmp.replace(last)
        (run_dir / "history.json").write_text(json.dumps(hist))
        save_ae(run_dir / "ae.pt", model, config)

    acc, n_acc, bad, t0, s0, done_here = defaultdict(float), 0, 0, time.time(), step, 0
    while step < steps and not (stop_after is not None and done_here >= stop_after):
        for b in loader:
            model.train()
            b = train_ds.prepare(b, device)
            if use_fast:
                b["x"] = channels_last(b["x"])
            n = len(b["x"])
            per = -(-n // accum)
            opt.zero_grad(set_to_none=True)
            total, parts, finite = 0.0, defaultdict(float), True
            for lo in range(0, n, per):
                sb = b if accum == 1 else {k: v[lo:lo + per] if torch.is_tensor(v) else v for k, v in b.items()}
                with torch.autocast(device, dtype=torch.bfloat16, enabled=amp and device == "cuda"):
                    out = model(sb["x"])
                loss_c, parts_c = ae_loss(out, sb)
                if not torch.isfinite(loss_c):
                    finite = False
                    break
                share = len(sb["x"]) / n
                (loss_c * share).backward()
                total += float(loss_c.detach()) * share
                for k, v in parts_c.items():
                    parts[k] += v * share
            if not finite:
                bad += 1
                if bad > 20:
                    raise RuntimeError("20 non-finite losses in a row")
                opt.zero_grad(set_to_none=True)
                continue
            bad = 0
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step(); sched.step()
            step += 1; done_here += 1
            acc["total"] += total * n
            for k, v in parts.items():
                acc[k] += v * n
            n_acc += n
            if step % log_every == 0 or step == steps:
                rate = (step - s0) / (time.time() - t0)
                log(f"step {step:6d}/{steps} | " + " ".join(f"{k} {v / n_acc:.4f}" for k, v in acc.items()) + f" | {rate:.1f} it/s | eta {(steps - step) / rate / 60:.0f} min")
                hist.append(dict(step=step, train={k: v / n_acc for k, v in acc.items()}))
                acc, n_acc = defaultdict(float), 0
            if step % eval_every == 0 or step == steps:
                rec = dict(step=step, val=eval_ae(model, val_loader, device, amp, val_ds.prepare))
                hist.append(rec)
                log("  val  " + " ".join(f"{k} {v:.4f}" for k, v in rec["val"].items()))
                recon_grid(model, val_ds, device, run_dir / f"recon_{step:06d}.jpg")
            if step % ckpt_every == 0 or step == steps:
                checkpoint()
            if step >= steps or (stop_after is not None and done_here >= stop_after):
                break
    checkpoint()
    return hist
