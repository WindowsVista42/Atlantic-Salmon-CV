"""Held-out ground truth vs predicted length / depth distributions (matched fish), for both pose models -> outputs/paper/fig_pred_dist.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_analysis as pa

out = ROOT / "outputs" / "paper"
f = pd.read_csv(out / "eval_fish.csv")
cols = [("fork length (cm)", "fork", 10), ("path length (cm)", "path", 10), ("median keypoint depth (m)", "depth", 1000)]
colors = {"ImageNet start": "#0072B2", "autoencoder start": "#D55E00"}
fig, ax = plt.subplots(2, 3, figsize=(13, 6.6), sharex="col", sharey="col")
res = {}
for j, (title, k, div) in enumerate(cols):
    gt = f[f.model == "ImageNet start"][f"gt_{k}"].to_numpy() / div            # all held-out fish (same rows for both models)
    lo, hi = np.nanpercentile(gt, [0.5, 99.5]); bins = np.linspace(lo * 0.9, hi * 1.1, 22)
    for i, (m, c) in enumerate(colors.items()):
        a = ax[i, j]
        d = f[(f.model == m) & f.hit.astype(bool)]
        pr = d[f"pred_{k}"].to_numpy() / div
        D, p = pa.ks_2samp(pr, gt)
        res[(k, m)] = (D, len(pr))
        a.hist(gt, bins, density=True, color="0.6", alpha=0.45, edgecolor="none", label=f"ground truth, all fish (n={len(gt)}), mean {gt.mean():{'.2f' if k == 'depth' else '.1f'}}")
        a.axvline(gt.mean(), color="0.6", ls="--", lw=2)
        a.hist(pr, bins, density=True, color=c, alpha=0.5, edgecolor="none", label=f"predicted (n={len(pr)}), D={D:.2f}, mean {pr.mean():{'.2f' if k == 'depth' else '.1f'}}")
        a.axvline(pr.mean(), color=c, ls="--", lw=2)
        a.set_title(f"{m}: {title}", fontsize=10)
        a.legend(fontsize=7)
        if i == 1: a.set_xlabel(title)
        if j == 0: a.set_ylabel("density")
plt.tight_layout(); plt.savefig(out / "fig_pred_dist.png", dpi=150)
for kk, v in res.items(): print(kk, "D=%.3f n=%d" % v)
print("gt mean/pred mean (cm/m):")
for title, k, div in cols:
    g = f[f.model == "ImageNet start"][f"gt_{k}"].mean() / div
    print(k, "gt %.2f" % g, {m: round(f[(f.model == m) & f.hit.astype(bool)][f"pred_{k}"].mean() / div, 2) for m in colors})
