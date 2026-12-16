"""One correctly detected held-out fish (autoencoder start): image with skeleton at left, top-down (X-Z) keypoints at right."""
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


def main(rank=0):
    fd, sources, *_ = pa.load_context()
    blob = pickle.loads((OUT / "eval_preds.pkl").read_bytes())
    f = pd.read_csv(OUT / "eval_fish.csv")
    h = f[(f.model == MODEL) & f.hit & (f.n_in_frame == 1) & f.e3_mean.between(30, 40)].copy()
    h = h.iloc[(h.e3_mean - 35).abs().argsort()]
    print(h[["recording", "frame", "e3_mean", "gt_path", "pred_path"]].head(8).to_string())
    r = h.iloc[rank]
    si = next(i for i, s in enumerate(sources) if r.recording in s.key)
    s, idx = sources[si], int(r.frame)
    rgb, _, Ks = fd.read_cache_entry(fd.frame_file(s, idx, fd.CACHE_ROOT))
    img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    gt = np.asarray(s.frames[idx][int(r.gt_index)])
    P, sc, K = blob["preds"][(si, idx)][MODEL]
    pr = min(P, key=lambda p: np.linalg.norm(p - gt, axis=1).mean())
    ug, up = project(gt, Ks), project(pr, K)

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1.5, 1]})
    a.imshow(img); a.axis("off")
    pts = np.vstack([ug, up]); x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    H, W = img.shape[:2]
    w = min((x1 - x0) * 1.8 + 80, W); hh = w * H / W
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    xa = min(max(cx - w / 2, 0), W - w); ya = min(max(cy - hh / 2, 0), H - hh)
    a.set_xlim(xa, xa + w); a.set_ylim(ya + hh, ya)
    a.set_title("camera view", fontsize=9)
    a.plot(up[:, 0], up[:, 1], "-", color=COLOR, lw=2, zorder=3)
    a.scatter(up[:, 0], up[:, 1], s=28, color=COLOR, edgecolor="white", lw=0.6, zorder=4)
    a.plot(ug[:, 0], ug[:, 1], "-", color="white", lw=1.2, zorder=4)
    a.scatter(ug[:, 0], ug[:, 1], s=36, facecolor="none", edgecolor="white", lw=1.3, zorder=5)

    g, p = gt / 10, pr / 10   # cm; camera frame, X right, Z away from the camera
    b.plot(p[:, 0], p[:, 2], "-", color=COLOR, lw=2, zorder=3)
    b.scatter(p[:, 0], p[:, 2], s=34, color=COLOR, edgecolor="white", lw=0.6, zorder=4, label="predicted")
    b.plot(g[:, 0], g[:, 2], "-", color="#8C8C8C", lw=1.2, zorder=2)
    b.scatter(g[:, 0], g[:, 2], s=40, facecolor="none", edgecolor="#4D4D4D", lw=1.3, zorder=5, label="annotated")
    b.set_aspect("equal", adjustable="datalim")
    b.set_xlabel("X (cm)"); b.set_ylabel("Z, depth (cm)")
    b.legend(frameon=False, fontsize=8.5, loc="best")
    pl_g, pl_p = pa.fish_geometry(gt)[1] / 10, pa.fish_geometry(pr)[1] / 10
    b.set_title("top-down view", fontsize=9)
    fig.suptitle(f"Annotated path length {pl_g:.1f} cm, predicted {pl_p:.1f} cm", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig_topdown.png", dpi=300, bbox_inches="tight")
    print(r.recording, idx, r.e3_mean)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
