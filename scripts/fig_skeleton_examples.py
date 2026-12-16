"""Predicted skeleton (autoencoder start) over annotated keypoints, with lengths, on held-out fish crops."""
import pickle, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_analysis as pa
from atlantic_salmon_cv.fishnet_aug import project

OUT = pa.ROOT / "outputs" / "paper"
MODEL, COLOR = "autoencoder start", "#D55E00"
N = 3


def main():
    fd, sources, *_ = pa.load_context()
    blob = pickle.loads((OUT / "eval_preds.pkl").read_bytes())
    key = {(s.key): i for i, s in enumerate(sources)}
    f = pd.read_csv(OUT / "eval_fish.csv")
    h = f[(f.model == MODEL) & f.hit & (f.n_in_frame == 1) & f.e3_mean.between(25, 45)].copy()
    h["rec"] = h.recording
    h = h[h.e3_mean < 40]
    rng = np.random.default_rng(1)
    rows = []
    for _, g in h.sample(frac=1, random_state=1).groupby("rec"):   # one per recording, then fill
        rows.append(g.iloc[0])
    rows = rows[:N] if len(rows) >= N else rows + [r for _, r in h.sample(N, random_state=2).iterrows()][:N - len(rows)]
    fig, ax = plt.subplots(1, len(rows), figsize=(11, 2.9))
    for a, r in zip(np.atleast_1d(ax), rows):
        si = key[r.recording] if r.recording in key else next(i for i, s in enumerate(sources) if r.recording in s.key)
        s, idx = sources[si], int(r.frame)
        rgb, _, Ks = fd.read_cache_entry(fd.frame_file(s, idx, fd.CACHE_ROOT))
        img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        gt = np.asarray(s.frames[idx][int(r.gt_index)])
        P, sc, K = blob["preds"][(si, idx)][MODEL]
        pr = min(P, key=lambda p: np.linalg.norm(p - gt, axis=1).mean())
        ug, up = project(gt, Ks), project(pr, K)
        pts = np.vstack([ug, up])
        x0, y0 = pts.min(0); x1, y1 = pts.max(0)
        m = 0.35 * max(x1 - x0, 1)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        H, W = img.shape[:2]
        w = min((x1 - x0) + 2 * m, W); hgt = w * 0.62
        if hgt > H:
            hgt = H; w = hgt / 0.62
        xa = min(max(cx - w / 2, 0), W - w); ya = min(max(cy - hgt / 2, 0), H - hgt)
        a.imshow(img); a.axis("off")
        a.set_xlim(xa, xa + w); a.set_ylim(ya + hgt, ya)
        a.plot(up[:, 0], up[:, 1], "-", color=COLOR, lw=2, zorder=3)
        a.scatter(up[:, 0], up[:, 1], s=26, color=COLOR, edgecolor="white", lw=0.6, zorder=4)
        a.scatter(ug[:, 0], ug[:, 1], s=34, facecolor="none", edgecolor="white", lw=1.3, zorder=5)
        pl_gt = pa.fish_geometry(gt)[1] / 10; pl_pr = pa.fish_geometry(pr)[1] / 10
        a.set_title(f"annotated {pl_gt:.1f} cm, predicted {pl_pr:.1f} cm", fontsize=8.5)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=COLOR, marker="o", mec="white", lw=2), Line2D([], [], color="none", marker="o", mfc="none", mec="gray", mew=1.3)],
               ["predicted skeleton", "annotated keypoints"], loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "fig_skeleton_examples.png", dpi=300, bbox_inches="tight")
    print([(r.recording[-8:], int(r.frame), round(r.e3_mean, 1)) for r in rows])


if __name__ == "__main__":
    main()
