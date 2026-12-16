"""FishNet training and evaluation: loss, resumable step-based training loop, matching metrics, temporal-jitter measurement.

Used by notebooks/fishnet_poc.ipynb. A run is a directory `outputs/fishnet/runs/<name>/` with `last.pt` (model + optimiser + scheduler +
history, written every `ckpt_every` steps and used to resume an interrupted run), `best.pt` (lowest validation loss, weights + config)
and `history.json`. `save_model` writes the self-contained checkpoint that fish_model.load_checkpoint reads.
"""

import json
import math
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from atlantic_salmon_cv.fish_model import KEYPOINTS, decode_maps
from atlantic_salmon_cv.fishnet_aug import project

W_LOSS = dict(hm=1.0, off=1.0, z=1.0, p3d=1.0)
R_MAX = 14                      # cap on the supervised disc radius (cells)
GATE_MM = 100.0                 # a detection counts as a fish if the mean keypoint distance to it is below this


# ---- loss ---------------------------------------------------------------------------------------------------------------
def to_dev(b, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def region_cells(b, stride=4):
    """Cells that supervise offsets / depth: for each GT fish every cell within the disc where the heatmap target > 0.5
    (radius = 1.177 sigma). decode reads offsets / depth at the *predicted* peak, which can sit a few cells off the exact centre,
    so those cells must be trained too. For a cell (X, Y) shifted from the centre cell (cx, cy) the offset target is
    off + (cx - X, cy - Y) (same keypoint pixel, different reference cell); log z and the 3D label do not change."""
    out_h, out_w = b["hm"].shape[-2:]
    bi, fi = (b["valid"] > 0).nonzero(as_tuple=True)
    if len(bi) == 0:
        return None
    d = torch.arange(-R_MAX, R_MAX + 1, device=b["hm"].device)
    DY, DX = torch.meshgrid(d, d, indexing="ij")
    cy, cx = b["ctr"][bi, fi, 0], b["ctr"][bi, fi, 1]
    r2 = (1.177 * b["sig"][bi, fi]).clamp(min=1.0, max=R_MAX).pow(2)
    Y = cy[:, None, None] + DY
    X = cx[:, None, None] + DX
    m = (DY ** 2 + DX ** 2 <= r2[:, None, None]) & (Y >= 0) & (Y < out_h) & (X >= 0) & (X < out_w)
    n, a, c = m.nonzero(as_tuple=True)
    Yc, Xc = Y[n, a, c], X[n, a, c]
    w = (1.0 / m.sum((1, 2)).clamp(min=1).float())[n]                       # each fish counts equally
    off = b["off"][bi, fi][n] + torch.stack([cx[n] - Xc, cy[n] - Yc], -1)[:, None, :]
    return dict(b=bi[n], y=Yc, x=Xc, w=w, off=off, logz=b["logz"][bi, fi][n], P=b["P"][bi, fi][n], K=b["K"][bi][n], nfish=len(bi))


def fish_loss(out, b, stride=4, off_scale=32.0, w=W_LOSS):
    """out = (heat logits B x 1 x h x w, off B x 2nk x h x w [cells], logz B x nk x h x w [log mm]); b = batch dict on the device."""
    h, o, z = (t.float() for t in out)
    nk = z.shape[1]
    hm = b["hm"]
    p = torch.sigmoid(h).clamp(1e-4, 1 - 1e-4)
    pos = (hm == 1).float()
    neg = torch.log(1 - p) * p ** 2 * (1 - hm) ** 4 * (1 - pos)
    if "lm" in b:                                    # masked run: "no fish here" only counts where lm says so (fishnet_mask.py)
        neg = neg * b["lm"]
    l_hm = -((torch.log(p) * (1 - p) ** 2 * pos).sum() + neg.sum()) / pos.sum().clamp(min=1)
    rc = region_cells(b, stride)
    if rc is None:
        zero = 0 * (o.sum() + z.sum())
        parts = dict(hm=l_hm, off=zero, z=zero, p3d=zero)
    else:
        po = o[rc["b"], :, rc["y"], rc["x"]].view(-1, nk, 2)
        pz = z[rc["b"], :, rc["y"], rc["x"]]
        K, zz = rc["K"], pz.exp()
        u = (rc["x"][:, None] + po[..., 0]) * stride
        v = (rc["y"][:, None] + po[..., 1]) * stride
        P3 = torch.stack([(u - K[:, None, 2]) * zz / K[:, None, 0], (v - K[:, None, 3]) * zz / K[:, None, 1], zz], -1)
        agg = lambda t: (t * rc["w"]).sum() / rc["nfish"]
        parts = dict(hm=l_hm, off=agg(((po - rc["off"]).abs() / off_scale).mean((1, 2))), z=agg((pz - rc["logz"]).abs().mean(1)),
                     p3d=agg(((P3 - rc["P"]).abs() / 100).mean((1, 2))))
    total = sum(w[k] * parts[k] for k in parts)
    return total, {k: float(v.detach()) for k, v in parts.items()}


# ---- evaluation ---------------------------------------------------------------------------------------------------------
@torch.no_grad()
def collect(model, loader, device, amp=False):
    """Run the model over a loader -> list of per-sample dicts (maps on the CPU, GT fish, source, frame)."""
    model.eval()
    rows = []
    for b in loader:
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp and device == "cuda"):
            h, o, z = model(b["x"].to(device))
        h, o, z = torch.sigmoid(h.float()).cpu(), o.float().cpu(), z.float().cpu()
        for i in range(len(h)):
            gt = [b["P"][i, f].double().numpy() for f in range(b["valid"].shape[1]) if b["valid"][i, f]]
            rows.append(dict(h=h[i, 0], o=o[i], z=z[i], K=b["K"][i].double().numpy(), gt=gt, src=int(b["src"][i]), idx=int(b["idx"][i])))
    return rows


def match(pred, gt, gate=GATE_MM):
    """Greedy one-to-one matching by mean keypoint distance. -> [(pred index, gt index, cost)], nearest-detection cost per GT fish."""
    if not pred or not gt:
        return [], []
    cost = np.array([[np.linalg.norm(p[0] - g, axis=1).mean() for g in gt] for p in pred])
    nearest = cost.min(0).tolist()
    pairs, c = [], cost.copy()
    for _ in range(min(len(pred), len(gt))):
        pi, gi = np.unravel_index(np.argmin(c), c.shape)
        if c[pi, gi] >= gate:
            break
        pairs.append((int(pi), int(gi), float(c[pi, gi])))
        c[pi, :] = np.inf
        c[:, gi] = np.inf
    return pairs, nearest


def evaluate_rows(rows, stride=4, thr=0.3, gate=GATE_MM, px_scale=2.0):
    """Metrics from `collect` output. 2D error is reported in full-size pixels (`px_scale` = full size / network input).
    Returns (metrics dict, per-fish records) where each record has the source, frame, per-keypoint 3D error, lengths."""
    nk = rows[0]["z"].shape[0] if rows else len(KEYPOINTS)
    fish, n_gt = [], 0
    n_pred = fp_empty = n_empty = hits = 0
    nearest_all = []
    for r in rows:
        pred = decode_maps(r["h"], r["o"], r["z"], r["K"], stride, thr)
        gt = r["gt"]
        n_gt += len(gt)
        n_pred += len(pred)
        if not gt:
            n_empty += 1
            fp_empty += len(pred)
        pairs, nearest = match(pred, gt, gate)
        nearest_all += nearest
        hits += len(pairs)
        for pi, gi, _ in pairs:
            p, g = pred[pi][0], gt[gi]
            fish.append(dict(src=r["src"], idx=r["idx"], e3=np.linalg.norm(p - g, axis=1), e2=np.linalg.norm(project(p, r["K"]) - project(g, r["K"]), axis=1) * px_scale,
                             fork=(float(np.linalg.norm(p[0] - p[-1])), float(np.linalg.norm(g[0] - g[-1]))),
                             path=(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()), float(np.linalg.norm(np.diff(g, axis=0), axis=1).sum())),
                             dz=float(np.mean(p[:, 2] - g[:, 2]))))
    e3 = np.array([f["e3"] for f in fish]).reshape(-1, nk)
    fe = np.array([f["fork"][0] - f["fork"][1] for f in fish])
    pe = np.array([f["path"][0] - f["path"][1] for f in fish])
    m = dict(n_gt=n_gt, hits=hits, recall=hits / max(n_gt, 1), n_pred=n_pred, fp_total=n_pred - hits, fp_on_empty=fp_empty, n_empty=n_empty,
             err3d_kp=e3.mean(0) if len(e3) else np.full(nk, np.nan), err3d=float(e3.mean()) if len(e3) else float("nan"),
             err3d_med=float(np.median(e3)) if len(e3) else float("nan"),
             err2d_px=float(np.mean([f["e2"].mean() for f in fish])) if fish else float("nan"),
             fork_err=float(fe.mean()) if len(fe) else float("nan"), fork_abs=float(np.abs(fe).mean()) if len(fe) else float("nan"),
             fork_abs_pct=float(np.mean([abs(f["fork"][0] - f["fork"][1]) / f["fork"][1] for f in fish]) * 100) if fish else float("nan"),
             path_abs=float(np.abs(pe).mean()) if len(pe) else float("nan"), nearest_err=float(np.mean(nearest_all)) if nearest_all else float("nan"))
    return m, fish


def fmt(m):
    return (f"recall {m['hits']}/{m['n_gt']} | FP {m['fp_total']} (on {m['n_empty']} empty frames: {m['fp_on_empty']}) | "
            f"3D err {m['err3d']:.1f} mm (median {m['err3d_med']:.1f}; per kp {np.round(m['err3d_kp'], 1)}) | 2D {m['err2d_px']:.1f} px | "
            f"fork |err| {m['fork_abs']:.1f} mm ({m['fork_abs_pct']:.1f}%, signed {m['fork_err']:+.1f})")


@torch.no_grad()
def eval_loss(model, loader, device, stride=4, off_scale=32.0, amp=False):
    model.eval()
    tot, n = defaultdict(float), 0
    for b in loader:
        b = to_dev(b, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp and device == "cuda"):
            out = model(b["x"])
        _, parts = fish_loss(out, b, stride, off_scale)
        for k, v in parts.items():
            tot[k] += v * len(b["x"])
        n += len(b["x"])
    tot = {k: v / max(n, 1) for k, v in tot.items()}
    tot["total"] = sum(W_LOSS[k] * tot[k] for k in W_LOSS)
    return tot


# ---- temporal stability -------------------------------------------------------------------------------------------------
def track_jitter(preds, start_gt, gate=GATE_MM, follow_gate=150.0):
    """preds: per consecutive frame, the decoded detections [(P (nk,3), score)]. Follows the detection nearest to `start_gt` at the first
    frame and then the nearest to the previous frame's. -> dict(n, z_jerk_mm, fork_cv) or None if the first frame has no match.
    z_jerk = mean |z[t+1] - 2 z[t] + z[t-1]| over keypoints and frames: for smoothly moving fish this is ~0, so it measures depth flicker."""
    track, prev = [], np.asarray(start_gt)
    for k, pr in enumerate(preds):
        if not pr:
            break
        d = [np.linalg.norm(P - prev, axis=1).mean() for P, _ in pr]
        j = int(np.argmin(d))
        if d[j] > (gate if k == 0 else follow_gate):
            break
        track.append(pr[j][0])
        prev = pr[j][0]
    if len(track) < 5:
        return None
    Z = np.array([P[:, 2] for P in track])
    L = np.array([np.linalg.norm(P[0] - P[-1]) for P in track])
    return dict(n=len(track), z_jerk_mm=float(np.abs(Z[2:] - 2 * Z[1:-1] + Z[:-2]).mean()), fork_cv=float(L.std() / L.mean()))


# ---- checkpoints --------------------------------------------------------------------------------------------------------
def make_config(name, arch, data, sources, train_samples, val_samples, aug, train_info):
    """Everything needed to rebuild and use a model later, plus where it came from."""
    return dict(
        name=name, keypoints=list(KEYPOINTS), arch=arch,
        input=dict(full_w=sources[0].size[0], full_h=sources[0].size[1], in_w=data["in_w"], in_h=data["in_h"], mean=list(data["mean"]), std=list(data["std"]),
                   frames=data["frames"], frame_gap=data["gap"],
                   channels="per frame, newest first: RGB normalised, depth in metres (holes 0), validity mask"),
        decode=dict(thr=0.3, maxf=data["maxf"], gate_mm=GATE_MM, output=f"{arch['nk']} keypoints x (x,y,z) mm in the rectified left camera frame; K scaled to the input"),
        train=dict(sources=[dict(key=s.key, svo=str(s.svo), calibration=str(s.calibration), depth_mode=s.depth_mode, K=s.K, sessions=s.sessions) for s in sources],
                   train=[[sources[i].key, int(j)] for i, j in train_samples], val=[[sources[i].key, int(j)] for i, j in val_samples],
                   aug=asdict(aug) if aug is not None else None, saved=time.strftime("%Y-%m-%d %H:%M:%S"), **train_info))


def save_model(path, model, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, config=config), tmp)
    tmp.replace(path)


# ---- training loop ------------------------------------------------------------------------------------------------------
def train(model, train_ds, val_ds, run_dir, config, *, steps, batch=16, lr_enc=1e-4, lr_head=4e-4, warmup=300, workers=8, eval_every=1000,
          ckpt_every=500, log_every=100, device="cuda", amp=True, seed=0, stride=4, off_scale=32.0, thr=0.3, extra_val=None, log=print,
          stop_after=None, accum=1, worker_init=None):
    """Train for `steps` optimiser steps (cosine schedule), resuming from run_dir/last.pt when it exists.
    accum: run each batch as this many smaller pieces and add up their gradients (same batch size per optimiser step, less GPU memory:
    the peak is about that of batch / accum). The heatmap loss is normalised per piece, so it differs very slightly from accum=1.
    worker_init: function run in every training loader worker at start-up (e.g. rgbd_ae.one_thread: one OpenCV thread each).
    extra_val: {name: dataset} evaluated at every eval too (e.g. the held-out set under heavy augmentation).
    stop_after: stop (without finishing the schedule) after this many steps in this call; used by smoke tests."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    enc = list(model.enc.parameters())
    enc_ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([dict(params=enc, lr=lr_enc), dict(params=rest, lr=lr_head)], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) if s < warmup else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))
    step, hist, best = 0, [], float("inf")
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, hist, best = ck["step"], ck["hist"], ck["best"]
        log(f"resumed {run_dir.name} at step {step}/{steps}")
    g = torch.Generator().manual_seed(seed + step)
    kw = dict(num_workers=workers, persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None, pin_memory=device == "cuda", worker_init_fn=worker_init)
    loader = DataLoader(train_ds, batch_size=batch, shuffle=True, drop_last=True, generator=g, **kw)
    val_loader = DataLoader(val_ds, batch_size=batch, num_workers=min(workers, 4), persistent_workers=workers > 0)
    extra = {k: DataLoader(v, batch_size=batch, num_workers=min(workers, 4)) for k, v in (extra_val or {}).items()}

    def checkpoint():
        tmp = last.with_suffix(".tmp")
        torch.save(dict(state_dict=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, hist=hist, best=best, config=config), tmp)
        tmp.replace(last)
        (run_dir / "history.json").write_text(json.dumps(hist, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))

    acc, n_acc, bad, t0, s0 = defaultdict(float), 0, 0, time.time(), step
    done_here = 0
    while step < steps and not (stop_after is not None and done_here >= stop_after):
        for b in loader:
            model.train()
            b = to_dev(b, device)
            if hasattr(train_ds, "finish_batch"):
                b = train_ds.finish_batch(b)         # GPU augmentation (FishClips(gpu_photo=True)); a no-op otherwise
            n = len(b["x"])
            per = -(-n // accum)
            opt.zero_grad(set_to_none=True)
            parts, total, finite = defaultdict(float), 0.0, True
            for lo in range(0, n, per):
                sb = b if accum == 1 else {k: v[lo:lo + per] if torch.is_tensor(v) else v for k, v in b.items()}
                with torch.autocast(device, dtype=torch.bfloat16, enabled=amp and device == "cuda"):
                    out = model(sb["x"])
                loss_c, parts_c = fish_loss(out, sb, stride, off_scale)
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
            for k, v in parts.items():
                acc[k] += v * len(b["x"])
            acc["total"] += total * len(b["x"]); n_acc += len(b["x"])
            if step % log_every == 0 or step == steps:
                rate = (step - s0) / (time.time() - t0)
                log(f"step {step:6d}/{steps} | " + " ".join(f"{k} {v / n_acc:.3f}" for k, v in acc.items()) + f" | {rate:.1f} it/s | eta {(steps - step) / rate / 60:.0f} min")
                hist.append(dict(step=step, train={k: v / n_acc for k, v in acc.items()}))
                acc, n_acc = defaultdict(float), 0
            if step % eval_every == 0 or step == steps:
                rec = dict(step=step, val_loss=eval_loss(model, val_loader, device, stride, off_scale))
                rec["val"], _ = evaluate_rows(collect(model, val_loader, device), stride, thr)
                for name, ld in extra.items():
                    rec[name], _ = evaluate_rows(collect(model, ld, device), stride, thr)
                hist.append(rec)
                log(f"  val  loss {rec['val_loss']['total']:.3f} | {fmt(rec['val'])}")
                for name in extra:
                    log(f"  {name:5s} {fmt(rec[name])}")
                if rec["val_loss"]["total"] < best:
                    best = rec["val_loss"]["total"]
                    save_model(run_dir / "best.pt", model, config)
            if step % ckpt_every == 0 or step == steps:
                checkpoint()
            if step >= steps or (stop_after is not None and done_here >= stop_after):
                break
    checkpoint()
    return hist
