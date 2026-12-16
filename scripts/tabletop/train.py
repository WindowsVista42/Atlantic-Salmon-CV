"""
Train a multi-task U-Net (fish mask + snout/fork heatmaps).

  # RGB model, validate on fold 0 (all datasets)
  python train.py --manifest manifest_prepared.csv --root DATA --out runs/rgb_f0 --fold 0

  # RGB-D model: restrict to the dataset that has depth (4-channel input)
  python train.py ... --out runs/rgbd_f0 --fold 0 --use_depth --datasets rgbd

  # final model on all dev folds (no validation, saves the last epoch)
  python train.py ... --out runs/rgb_final --fold -1 --epochs 120
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from fish_data import (FishDataset, IMG_SIZE, build_model, decode_keypoints, kps_to_original, load_manifest,
                       meta_to_dict, prob_to_original_mask)


def dice_loss(logit, target, eps=1.0):
    p = torch.sigmoid(logit)
    inter = (p * target).sum((1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + eps)).mean()


def compute_loss(out, mask, hm):
    seg = F.binary_cross_entropy_with_logits(out[:, :1], mask) + dice_loss(out[:, :1], mask)
    heat = torch.sigmoid(out[:, 1:])
    w = 1.0 + 20.0 * hm                                    # up-weight the (tiny) area around each keypoint
    heat_loss = ((w * (heat - hm) ** 2).sum((2, 3)) / (hm.sum((2, 3)) + 1.0)).mean()
    return seg + heat_loss, seg.detach(), heat_loss.detach()


@torch.no_grad()
def validate(model, loader, df, device, size):
    model.eval()
    errs_px, errs_cm, dices = [], [], []
    for b in loader:
        out = model(b["x"].to(device)).float().cpu()
        prob = torch.sigmoid(out).numpy()
        for j in range(len(b["idx"])):
            m = meta_to_dict(b["meta"][j].numpy())
            kp = kps_to_original(decode_keypoints(prob[j, 1:]), m)
            gt = b["kps_orig"][j].numpy()
            e = np.linalg.norm(kp - gt, axis=1)
            errs_px.append(e.mean())
            errs_cm.append(e.mean() * df.iloc[int(b["idx"][j])].cm_per_px)
            pm = prob[j, 0] > 0.5
            gm = b["mask"][j, 0].numpy() > 0.5
            dices.append(2 * (pm & gm).sum() / (pm.sum() + gm.sum() + 1e-8))
    return dict(kp_px=float(np.mean(errs_px)), kp_cm=float(np.mean(errs_cm)), dice=float(np.mean(dices)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=0, help="validation fold; -1 = train on all dev folds, no validation")
    ap.add_argument("--datasets", nargs="*", default=None, help="restrict to these dataset names")
    ap.add_argument("--exclude_sessions", nargs="*", default=None, help="drop every image of these sessions from training (held-out-session tests)")
    ap.add_argument("--use_depth", action="store_true")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img_size", type=int, default=IMG_SIZE)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--val_every", type=int, default=1, help="validate every N epochs (the last epoch always)")
    ap.add_argument("--no_channels_last", action="store_true", help="CUDA only: disable channels_last memory format")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    cuda = device == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = True                # fixed 512x512 inputs -> pick the fastest convolution kernels
    cl = cuda and not a.no_channels_last
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_manifest(a.manifest)
    df = df[df.split == "dev"]                              # the test set is never touched here
    if a.datasets:
        df = df[df.dataset.isin(a.datasets)]
    if a.exclude_sessions:
        df = df[~df.session.astype(str).isin(a.exclude_sessions)]
    if a.use_depth:
        df = df[df.depth_path.str.len() > 0]
    tr = df[df.fold != a.fold] if a.fold >= 0 else df
    va = df[df.fold == a.fold] if a.fold >= 0 else None
    print(f"train images: {len(tr)} (fish: {tr.fish_id.nunique()}) | val images: {0 if va is None else len(va)} | device: {device}")

    tl = DataLoader(FishDataset(tr, a.root, a.use_depth, True, a.img_size), batch_size=a.bs, shuffle=True,
                    num_workers=a.workers, drop_last=len(tr) > a.bs, persistent_workers=a.workers > 0, pin_memory=cuda)
    vl = None
    if va is not None and len(va):
        vl = DataLoader(FishDataset(va, a.root, a.use_depth, False, a.img_size), batch_size=a.bs, num_workers=a.workers,
                        persistent_workers=a.workers > 0, pin_memory=cuda)

    model = build_model(a.use_depth, a.encoder, not a.no_pretrained).to(device)
    if cl:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tl), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best, history = 1e9, []
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), []
        for b in tl:
            x, mask, hm = (b["x"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True),
                           b["hm"].to(device, non_blocking=True))
            if cl:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device, enabled=device == "cuda"):
                o = model(x)
            loss, ls, lh = compute_loss(o.float(), mask, hm)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot.append(loss.detach())                       # no per-step GPU sync
        rec = dict(epoch=ep, train_loss=float(torch.stack(tot).float().mean().item()))
        if vl is not None and ((ep + 1) % a.val_every == 0 or ep == a.epochs - 1):
            rec.update(validate(model, vl, va.reset_index(drop=True), device, a.img_size))
            score = rec["kp_cm"]
            if score < best:
                best = score
                torch.save(dict(state=model.state_dict(), use_depth=a.use_depth, encoder=a.encoder,
                                img_size=a.img_size, epoch=ep, val=rec), out / "best.pt")
        history.append(rec)
        print(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
              f"| {time.time() - t0:.0f}s")

    torch.save(dict(state=model.state_dict(), use_depth=a.use_depth, encoder=a.encoder, img_size=a.img_size,
                    epoch=a.epochs - 1), out / "last.pt")
    json.dump(history, open(out / "history.json", "w"), indent=1)
    print("done. best val kp error (cm):", best if vl is not None else "n/a (no validation)")


if __name__ == "__main__":
    main()
