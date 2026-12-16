"""
One picture per fish with everything on it: the photo, the predicted mask (tinted fill + outline), the snout and fork heatmaps
(amber and magenta glow), the decoded keypoints and the predicted snout-fork length drawn as a labelled line.

  python show_overlay.py --ckpt runs/rgb_final/last.pt --manifest manifest_prepared.csv --root ./ --conf ~/Downloads/SN15044540.conf \
      --ids rgbd_003 rgbd_017 --out show_overlay/
  python show_overlay.py --ckpt runs/rgb_final/last.pt --manifest manifest_prepared.csv --root ./ --conf ~/Downloads/SN15044540.conf \
      --n 6 --splits test --out show_overlay/            # random held-out fish
  python show_overlay.py --ckpt ... --images some_photo.jpg --cm_per_px 0.0448 --out show_overlay/      # a photo outside the manifest

Scale (cm per pixel), in this order: depth under the PREDICTED mask / factory fx (needs --manifest depth + --conf; the blind scale the pipeline uses),
else --cm_per_px, else the length is shown in pixels. The length is the raw snout-fork length from the keypoints (before the length calibration).
--mock_from_labels draws the same layout from your hand labels instead of a network (to check the look without a checkpoint).
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import torch

from fish_data import build_model, load_manifest, make_heatmaps, read_depth_mm, read_mask, read_rgb, resolve
from show_prediction import predict

MASK_RGB, SNOUT_RGB, FORK_RGB = (37, 125, 224), (255, 176, 0), (238, 63, 176)


def glow(h, rgb, gain=0.85):
    a = np.clip(h, 0, 1) ** 0.8 * gain
    a[h < 0.05] = 0
    out = np.zeros(h.shape + (4,), np.float32)
    out[..., :3] = np.array(rgb, np.float32) / 255.0
    out[..., 3] = a
    return out


def render(rgb, res, cm_per_px, scale_note, title):
    h, w = rgb.shape[:2]
    ys, xs = np.where(res["seg"] > 0)
    if len(xs):
        mx, my = 0.07 * (xs.max() - xs.min()), 0.30 * (ys.max() - ys.min()) + 0.03 * h
        x0, x1 = int(max(0, xs.min() - mx)), int(min(w, xs.max() + mx))
        y0, y1 = int(max(0, ys.min() - my)), int(min(h, ys.max() + my))
    else:
        x0, y0, x1, y1 = 0, 0, w, h
    sl = (slice(y0, y1), slice(x0, x1))
    fig, ax = plt.subplots(figsize=(11, (0.9 if title else 0.3) + 10.2 * (y1 - y0) / max(x1 - x0, 1)))
    ax.imshow(rgb[sl])
    m = res["seg"][sl] > 0
    fill = np.zeros(m.shape + (4,), np.float32)
    fill[m] = (*[c / 255.0 for c in MASK_RGB], 0.32)
    ax.imshow(fill)
    for c in cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        ax.plot(c[:, 0, 0], c[:, 0, 1], color="white", lw=1.6)
    ax.imshow(glow(res["snout_hm"][sl], SNOUT_RGB))
    ax.imshow(glow(res["fork_hm"][sl], FORK_RGB))
    (sx, sy), (fx, fy) = [(p[0] - x0, p[1] - y0) for p in res["kp"]]
    px = float(np.hypot(fx - sx, fy - sy))
    halo = [pe.withStroke(linewidth=4.2, foreground="black")]
    ax.plot([sx, fx], [sy, fy], color="white", lw=2.2, path_effects=halo, solid_capstyle="round", zorder=5)
    ax.plot(sx, sy, "o", color="#" + "%02x%02x%02x" % SNOUT_RGB, mec="white", mew=1.8, ms=12, zorder=6)
    ax.plot(fx, fy, "s", color="#" + "%02x%02x%02x" % FORK_RGB, mec="white", mew=1.8, ms=12, zorder=6)
    txt = f"{px * cm_per_px:.1f} cm" if cm_per_px else f"{px:,.0f} px"
    dx, dy = fx - sx, fy - sy
    n = np.array([-dy, dx]) / max(np.hypot(dx, dy), 1e-6)
    n = n if n[1] < 0 else -n                                   # put the label above the line
    mid = np.array([(sx + fx) / 2, (sy + fy) / 2]) + n * 0.07 * (y1 - y0)
    ang = np.degrees(np.arctan2(dy, dx))
    ang = ang - 180 if ang > 90 else ang + 180 if ang < -90 else ang
    ax.text(mid[0], mid[1], txt, color="white", fontsize=17, fontweight="bold", ha="center", va="center", rotation=ang, rotation_mode="anchor",
            path_effects=[pe.withStroke(linewidth=4, foreground="black")], zorder=7)
    ax.set_xlim(0, x1 - x0); ax.set_ylim(y1 - y0, 0); ax.axis("off")
    for k, (lab, col) in enumerate((("Predicted mask", MASK_RGB), ("Snout heatmap", SNOUT_RGB), ("Fork heatmap", FORK_RGB))):
        ax.add_patch(plt.Rectangle((0.012 + 0.2 * k, 0.012), 0.014, 0.03, transform=ax.transAxes, color=[c / 255 for c in col], ec="white", lw=1))
        ax.text(0.031 + 0.2 * k, 0.027, lab, transform=ax.transAxes, color="white", fontsize=11, va="center",
                path_effects=[pe.withStroke(linewidth=3, foreground="black")])
    if title:
        fig.suptitle(f"{title}   ({scale_note})", x=0.01, ha="left", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
    else:
        fig.tight_layout(pad=0.3)
    return fig, px, txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--manifest")
    ap.add_argument("--root", default=".")
    ap.add_argument("--conf")
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--splits", nargs="*", default=["test"])
    ap.add_argument("--cm_per_px", type=float, default=None)
    ap.add_argument("--mock_from_labels", action="store_true", help="draw from the hand labels instead of a network (layout check)")
    ap.add_argument("--title", action="store_true", help="add a title line (fish id, scale source); off by default")
    ap.add_argument("--out", default="show_overlay")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = ck = None
    device = "cpu"
    if not a.mock_from_labels:
        assert a.ckpt, "--ckpt is required (or use --mock_from_labels)"
        device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        ck = torch.load(a.ckpt, map_location=device, weights_only=False)
        assert not ck["use_depth"], "use the RGB-only network"
        model = build_model(False, ck["encoder"], pretrained=False).to(device)
        model.load_state_dict(ck["state"]); model.eval()
    fx_by_w = {}
    if a.conf:
        from intrinsics_check import read_fx
        fx_by_w = {w: fx for _, (w, fx) in read_fx(a.conf).items()}

    jobs = [(Path(p).stem, resolve(".", p), None) for p in a.images]
    if a.manifest:
        df = load_manifest(a.manifest).set_index("image_id", drop=False)
        sel = df.loc[a.ids] if a.ids else df[df.split.isin(a.splits)].sample(min(a.n or 3, int((df.split.isin(a.splits)).sum())), random_state=a.seed)
        jobs += [(str(r.image_id), resolve(a.root, r.rgb_path), r) for r in sel.itertuples()]
    assert jobs, "give --images, or --manifest with --ids / --n"
    for name, path, r in jobs:
        rgb = read_rgb(path)
        h, w = rgb.shape[:2]
        if a.mock_from_labels:
            assert r is not None, "--mock_from_labels needs manifest rows"
            seg = read_mask(resolve(a.root, r.mask_path))
            seg = (cv2.resize(seg, (w, h), interpolation=cv2.INTER_NEAREST) if seg.shape != (h, w) else seg) > 0
            kp = np.array([[r.snout_x, r.snout_y], [r.fork_x, r.fork_y]], float)
            hm = make_heatmaps(kp[:, ::1], max(h, w), 0.012 * max(h, w))
            res = dict(seg=seg.astype(np.uint8), snout_hm=hm[0][:h, :w], fork_hm=hm[1][:h, :w], kp=kp)
        else:
            res = predict(model, rgb, ck["img_size"], device)
        cm, note = a.cm_per_px, ("scale given" if a.cm_per_px else "no scale: length in pixels")
        if r is not None and fx_by_w and isinstance(getattr(r, "depth_path", ""), str) and r.depth_path:
            dep = read_depth_mm(resolve(a.root, r.depth_path), (h, w))
            v = dep[(res["seg"] > 0) & (dep > 0)]
            if v.size >= 500 and int(r.img_w) in fx_by_w:
                cm, note = float(np.median(v)) / 10.0 / fx_by_w[int(r.img_w)], "scale = depth under the predicted mask / camera focal length"
        title = (f"{name}  -  predicted snout-fork length" + ("   [MOCKUP from hand labels]" if a.mock_from_labels else "")) if a.title else None
        fig, px, txt = render(rgb, res, cm, note, title)
        fp = out / f"{name}_overlay.png"
        fig.savefig(fp, dpi=150); plt.close(fig)
        print(f"wrote {fp}   length {txt} ({px:,.0f} px)")


if __name__ == "__main__":
    main()
