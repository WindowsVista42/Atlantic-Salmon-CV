"""
What does the network see?  For each image: the photo, the predicted fish segmentation, the snout heatmap and the fork heatmap,
and the final keypoints joined by the length line.  (RGB-only checkpoint, the one the pipeline deploys.)

  python show_prediction.py --ckpt runs/rgb_final/last.pt --images path/img_001.jpg path/img_002.jpg --out show/
  python show_prediction.py --ckpt runs/rgb_final/last.pt --manifest manifest_prepared.csv --root ./ --n 6 --out show/     # random fish from the manifest
  python show_prediction.py ... --ids rgbd_003 rgb_017                                                                  # specific manifest rows

With --manifest the hand-labelled keypoints (white rings) and mask outline (green) are drawn too, so you can see where the network agrees.
Writes one <name>_prediction.png per image, plus prediction_grid.png when there is more than one.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from fish_data import (IMAGENET_MEAN, IMAGENET_STD, build_model, decode_keypoints, kps_to_original, largest_component, letterbox,
                       load_manifest, read_mask, read_rgb, resolve, prob_to_original_mask)


@torch.no_grad()
def predict(model, rgb, size, device):
    rgb_l, m = letterbox(rgb, size, cv2.INTER_AREA)
    x = ((rgb_l.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
    prob = torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(x))[None].to(device)))[0].cpu().numpy()   # (3, size, size)
    def back(p):
        crop = p[m["pady"]:m["pady"] + m["nh"], m["padx"]:m["padx"] + m["nw"]]
        return cv2.resize(crop, (m["w"], m["h"]), interpolation=cv2.INTER_LINEAR)
    seg = largest_component(prob_to_original_mask(prob[0], m))
    kp = kps_to_original(decode_keypoints(prob[1:]), m)
    return dict(seg=seg, seg_prob=back(prob[0]), snout_hm=back(prob[1]), fork_hm=back(prob[2]), kp=kp, snout_conf=float(prob[1].max()), fork_conf=float(prob[2].max()))


def draw(rgb, res, title, gt_kp=None, gt_mask=None):
    ys, xs = np.where(res["seg"] > 0)
    h, w = rgb.shape[:2]
    if len(xs):
        mx, my = 0.06 * (xs.max() - xs.min()), 0.25 * (ys.max() - ys.min()) + 0.03 * h
        x0, x1 = int(max(0, xs.min() - mx)), int(min(w, xs.max() + mx))
        y0, y1 = int(max(0, ys.min() - my)), int(min(h, ys.max() + my))
    else:
        x0, y0, x1, y1 = 0, 0, w, h
    sl = (slice(y0, y1), slice(x0, x1))
    asp = (y1 - y0) / max(x1 - x0, 1)
    fig, ax = plt.subplots(1, 4, figsize=(17, 0.7 + 4.15 * asp * 1.0), constrained_layout=True)
    panels = ["1. Photo", "2. Segmentation (mask)", "3. Snout heatmap", "4. Fork heatmap"]
    for a, t in zip(ax, panels):
        a.imshow(rgb[sl]); a.set_title(t, fontsize=11, loc="left"); a.axis("off")
    # segmentation: tinted fill + contour
    tint = np.zeros(rgb[sl].shape, np.uint8); tint[...] = (37, 125, 224)
    m = res["seg"][sl] > 0
    ov = rgb[sl].copy(); ov[m] = (0.45 * ov[m] + 0.55 * tint[m]).astype(np.uint8)
    ax[1].imshow(ov)
    cs, _ = cv2.findContours(res["seg"][sl].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cs:
        ax[1].plot(c[:, 0, 0], c[:, 0, 1], color="#ffffff", lw=1.2)
    if gt_mask is not None:
        for c in cv2.findContours((gt_mask[sl] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            ax[1].plot(c[:, 0, 0], c[:, 0, 1], color="#2ca02c", lw=1.0, ls="--")
    ax[1].text(0.01, 0.02, f"area {int(res['seg'].sum()):,} px", transform=ax[1].transAxes, color="white", fontsize=9,
               bbox=dict(facecolor="black", alpha=0.45, pad=2, lw=0))
    # heatmaps: probability overlay, then the decoded keypoint
    (sx, sy), (fx, fy) = res["kp"]
    for a, key, conf, (kx, ky), colr in ((ax[2], "snout_hm", res["snout_conf"], (sx, sy), "#f47230"), (ax[3], "fork_hm", res["fork_conf"], (fx, fy), "#f47230")):
        a.imshow(rgb[sl]); im = a.imshow(np.ma.masked_less(res[key][sl], 0.05), cmap="turbo", alpha=0.65, vmin=0, vmax=1)
        a.plot(kx - x0, ky - y0, marker="+", color="white", ms=16, mew=2)
        a.text(0.01, 0.02, f"peak {conf:.2f}", transform=a.transAxes, color="white", fontsize=9, bbox=dict(facecolor="black", alpha=0.45, pad=2, lw=0))
    # keypoints + length line on the photo
    ax[0].plot([sx - x0, fx - x0], [sy - y0, fy - y0], color="#f47230", lw=1.6)
    ax[0].plot(sx - x0, sy - y0, "o", color="#f47230", mec="white", ms=9)
    ax[0].plot(fx - x0, fy - y0, "s", color="#f47230", mec="white", ms=9)
    ax[0].text(0.01, 0.02, f"snout-fork {np.hypot(fx - sx, fy - sy):,.0f} px", transform=ax[0].transAxes, color="white", fontsize=9,
               bbox=dict(facecolor="black", alpha=0.45, pad=2, lw=0))
    if gt_kp is not None:
        for (gx, gy), a in zip(gt_kp, (ax[0], ax[0])):
            a.plot(gx - x0, gy - y0, "o", mfc="none", mec="white", ms=15, mew=1.6)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--manifest")
    ap.add_argument("--root", default=".")
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=0, help="random fish from the manifest")
    ap.add_argument("--splits", nargs="*", default=["test"], help="manifest splits to sample from (default: held-out test fish)")
    ap.add_argument("--out", default="show")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    assert not ck["use_depth"], "this checkpoint expects a depth channel; use the RGB-only checkpoint (--fold -1 run)"
    model = build_model(False, ck["encoder"], pretrained=False).to(device)
    model.load_state_dict(ck["state"]); model.eval()

    jobs = [(Path(p).stem, resolve(".", p), None, None) for p in a.images]
    if a.manifest:
        df = load_manifest(a.manifest).set_index("image_id", drop=False)
        if a.ids:
            sel = df.loc[a.ids]
        else:
            pool = df[df.split.isin(a.splits)]
            sel = pool.sample(min(a.n or 4, len(pool)), random_state=a.seed)
        for r in sel.itertuples():
            gt = np.array([[r.snout_x, r.snout_y], [r.fork_x, r.fork_y]])
            jobs.append((str(r.image_id), resolve(a.root, r.rgb_path), gt, resolve(a.root, r.mask_path)))
    assert jobs, "give --images, or --manifest with --n / --ids"

    figs = []
    for name, path, gt, mpath in jobs:
        rgb = read_rgb(path)
        res = predict(model, rgb, ck["img_size"], device)
        gm = None
        if mpath is not None:
            gm = read_mask(mpath)
            if gm.shape != rgb.shape[:2]:
                gm = cv2.resize(gm, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        title = f"{name}   (orange line = predicted snout-fork length" + ("; white rings = your labels; green dashes = your mask)" if gt is not None else ")")
        fig = draw(rgb, res, title, gt, gm)
        fp = out / f"{name}_prediction.png"
        fig.savefig(fp, dpi=130); plt.close(fig)
        figs.append(fp)
        print("wrote", fp)
    if len(figs) > 1:
        ims = [plt.imread(f) for f in figs]
        fig, ax = plt.subplots(len(ims), 1, figsize=(17, 3.9 * len(ims)))
        for a_, im in zip(np.atleast_1d(ax), ims):
            a_.imshow(im); a_.axis("off")
        fig.tight_layout(pad=0.2); fig.savefig(out / "prediction_grid.png", dpi=110); plt.close(fig)
        print("wrote", out / "prediction_grid.png")


if __name__ == "__main__":
    main()
