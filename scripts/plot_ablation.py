"""Grouped bars for the ablation table (recall, 3D error, false positives on empty frames) (no error bars; intervals are in the table) -> outputs/paper/fig_ablation.png"""
import re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
ROOT = Path(__file__).resolve().parents[1]
t = pd.read_csv(ROOT / "outputs" / "ablation" / "ablation_table.csv").set_index("variant")
num = lambda s: [float(x) for x in re.findall(r"[\d.]+", s)]            # "0.422 (0.293-0.533)" -> value, lo, hi
rows = {"RGB-D, augmented": ("ImageNet start", "autoencoder start"), "RGB only": ("rgbonly", "rgbonly_aeinit"), "no augmentation": ("noaug", "noaug_aeinit")}
metrics = [("recall", "recall (%)", 100), ("3D error mm", "3D error of matched fish (mm)", 1), ("FP per empty frame", "false positives per empty frame", 1)]
BLUE, ORANGE = "#0072B2", "#D55E00"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": .25})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, (col, title, sc) in zip(ax, metrics):
    for gi, (grp, keys) in enumerate(rows.items()):
        for bi, (key, c, lab) in enumerate(zip(keys, (BLUE, ORANGE), ("ImageNet start", "autoencoder start"))):
            v, lo, hi = [x * sc for x in num(t.loc[key, col])]
            few = grp == "no augmentation" and col == "3D error mm"          # only 6-7 matched fish: faded and hatched, marked with *
            x = gi + (bi - 0.5) * 0.40
            if few:      # faded fill and hatch, drawn without an outline; the outline goes on top, fully opaque
                a.bar(x, v, 0.34, facecolor=to_rgba(c, 0.2), edgecolor=to_rgba(c, 0.55), lw=0, hatch="//")
                a.bar(x, v, 0.34, facecolor="none", edgecolor=c, lw=1.7)
            else:
                a.bar(x, v, 0.34, facecolor=to_rgba(c, 0.4), edgecolor=c, lw=1.7, label=lab if gi == 0 else None)
            txt = f"{v:.0f}%" if col == "recall" else f"{v:.1f} mm" if col == "3D error mm" else f"{v:.3f}"
            a.annotate(txt + ("*" if few else ""), (x, v), xytext=(0, 1.75), textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=c)
    a.margins(y=0.12)
    a.set_xticks(range(3), list(rows)); a.set_title(title, fontsize=10)
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(facecolor=to_rgba(c, 0.4), edgecolor=c, lw=1.7, label=l) for c, l in ((BLUE, "ImageNet start"), (ORANGE, "autoencoder start"))], frameon=False, fontsize=8)
fig.text(0.5, -0.02, "Single training run per bar. * Based on only 6 or 7 matched fish.", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(ROOT / "outputs" / "paper" / "fig_ablation.png", dpi=300, bbox_inches="tight")
print("ok")
