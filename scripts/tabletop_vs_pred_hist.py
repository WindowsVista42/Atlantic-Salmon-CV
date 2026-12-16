"""Path-length histograms with KS D: annotated vs tabletop ground truth, annotated held-out vs each model's predictions.
Writes outputs/paper/fig_tabletop_dist.png (means in the key) and fig_tabletop_dist_labeled.png (means written on the lines)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_analysis as pa
out = ROOT / "outputs" / "paper"
tt = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else r"C:/Users/abc/.claude/uploads/9459d5a8-f0c5-4c60-94fa-703622f2dd97/2ed68c32-data.csv")
gt = tt.length_cm.to_numpy(float)
fish = pd.read_csv(out / "data_fish.csv"); fish = fish[fish.split.isin(["train", "held-out"])]
ann_all = fish.path_mm.to_numpy() / 10
ann_ho = fish[fish.split == "held-out"].path_mm.to_numpy() / 10
ev = pd.read_csv(out / "eval_fish.csv"); hit = ev[ev.hit.astype(bool)]
pi = hit[hit.model == "ImageNet start"].pred_path.to_numpy() / 10
pe = hit[hit.model == "autoencoder start"].pred_path.to_numpy() / 10
GRAY, BLUE, ORANGE, GREEN = "#8C8C8C", "#0072B2", "#D55E00", "#009E73"
bins = np.linspace(36, 72, 19)
def ks_txt(x, y):
    d, p = pa.ks_2samp(x, y)
    ps = "p<0.001" if p < 0.001 else "p<0.01" if p < 0.01 else f"p={p:.2f}"
    return f"(KS D={d:.2f}, {ps})"


def make(path, mean_in_key):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9 if mean_in_key else 3.4), sharey=True, sharex=True)

    def h(a, v, color, label):
        a.hist(v, bins, density=True, color=color, alpha=0.4, edgecolor="none")
        a.hist(v, bins, density=True, histtype="step", color=color, lw=1.7)
        a.axvline(np.mean(v), color=color, ls="--", lw=2)
        a.__dict__.setdefault("_keys", []).append(Patch(facecolor=to_rgba(color, 0.4), edgecolor=color, lw=1.7, label=f"{label}, mean {np.mean(v):.1f} cm" if mean_in_key else label))
        a.__dict__.setdefault("_means", []).append((np.mean(v), color))

    h(ax[0], ann_all, GRAY, f"annotated, all fish (n={len(ann_all)})")
    h(ax[0], gt, GREEN, f"ground truth, tabletop (n={len(gt)})")
    ax[0].set_title(f"annotated vs ground truth {ks_txt(ann_all, gt)}", fontsize=9)
    h(ax[1], ann_ho, GRAY, f"annotated, held-out (n={len(ann_ho)})")
    h(ax[1], pi, BLUE, f"ImageNet start predictions (n={len(pi)})")
    ax[1].set_title(f"annotated vs ImageNet start {ks_txt(ann_ho, pi)}", fontsize=9)
    h(ax[2], ann_ho, GRAY, f"annotated, held-out (n={len(ann_ho)})")
    h(ax[2], pe, ORANGE, f"autoencoder start predictions (n={len(pe)})")
    ax[2].set_title(f"annotated vs autoencoder start {ks_txt(ann_ho, pe)}", fontsize=9)
    if not mean_in_key:
        ax[0].set_ylim(0, 0.12)
    for a in ax:
        a.grid(alpha=.25); a.set_xlabel("path length (cm)")
        a.legend(handles=a._keys, fontsize=7, loc="upper left")
        if not mean_in_key:
            top = a.get_ylim()[1]
            ann = next(m for m, c in a._means if c == GRAY)                                     # annotated mean = the reference
            for m, c in a._means:
                side = "right" if m < ann else "left"                                         # the lower mean's label goes on its left, the higher one's on its right
                is_ann = c == GRAY
                txt = f"mean {m:.1f} cm" if is_ann else f"mean {m:.1f} cm ({(m - ann) / ann * 100:+.1f}%)"
                a.text(m + (-0.3 if side == "right" else 0.3), top * (0.92 if is_ann else 0.80), txt, color=c, rotation=0, ha=side, va="center", fontsize=6.5, fontweight="bold",
                       bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax[0].set_ylabel("density")
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.close(fig)


make(out / "fig_tabletop_dist.png", True)
make(out / "fig_tabletop_dist_labeled.png", False)
print("ok")
