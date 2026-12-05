"""Draws the fish skeleton model architecture diagram to docs/fishnet_architecture.{png,svg}.

    uv run python scripts/make_architecture_diagram.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs"
KP = ["#3b6bff", "#22c55e", "#ff9f1c", "#ef4444"]            # snout, mid-body, peduncle, fork
INK, MUTED = "#1f2937", "#6b7280"
C_IN, C_NET, C_HEAD, C_DEC, C_OUT = "#dbeafe", "#e5e7eb", "#fef3c7", "#dcfce7", "#fce7f3"

fig, ax = plt.subplots(figsize=(18, 7.6))
ax.set_xlim(0, 140); ax.set_ylim(0, 60); ax.axis("off")


def box(x, y, w, h, title, body="", fc="white", tsize=11.5, bsize=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=INK, lw=1.4))
    ax.text(x + w / 2, y + h - 1.9, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=INK, linespacing=1.3)
    if body:
        ax.text(x + w / 2, y + h - 5.6 - 2.3 * title.count("\n"), body, ha="center", va="top", fontsize=bsize, color=INK,
                linespacing=1.45)


def arrow(x1, y1, x2, y2, style="-|>", ls="-", color=INK, rad=0.0, lw=1.6, z=2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=16, lw=lw, ls=ls, color=color,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z))


ax.text(70, 58, "Fish skeleton model: RGB-D in, 3D keypoints out (CenterNet-style, one pass)", ha="center", fontsize=15,
        fontweight="bold", color=INK)

# 1. inputs
ax.text(13, 51.5, "INPUT", ha="center", fontsize=10, color=MUTED, fontweight="bold")
for i, (t, c) in enumerate((("RGB (3 channels)", "#fecaca"), ("depth in meters (1)", "#bfdbfe"), ("validity mask (1)", "#e5e7eb"))):
    y = 41 - i * 4.2
    ax.add_patch(FancyBboxPatch((3 + i * 1.5, y), 18, 3.8, boxstyle="round,pad=0.1,rounding_size=0.6", fc=c, ec=INK, lw=1.2, zorder=2 + i))
    ax.text(3 + i * 1.5 + 9, y + 1.9, t, ha="center", va="center", fontsize=9.5, color=INK, zorder=5)
ax.text(13, 29.5, "one 640 x 360 x 5 image", ha="center", fontsize=10, color=INK)
box(3, 6, 18, 10, "camera matrix K", "fx, fy, cx, cy\n(per frame)", fc=C_IN, tsize=10.5, bsize=9)

# 2. encoder + FPN
box(29, 24, 23, 26, "ConvNeXt-Tiny\nencoder",
    "pretrained on ImageNet\n\nfirst conv widened to\n5 channels (depth and\nmask weights start at 0)\n\nfeature maps at\nstrides 4, 8, 16, 32", fc=C_NET, tsize=11)
box(58, 24, 22, 26, "feature pyramid\n(FPN)",
    "merges coarse and\nfine feature maps\n\nresult: a 160 x 90\ngrid of feature\nvectors (128 ch)\n\nevery cell sees its 4 x 4\npatch plus wide context", fc=C_NET, tsize=11)
arrow(25.5, 38, 28.6, 38); arrow(52.3, 37, 57.6, 37)

# 3. heads
ax.text(99, 51.5, "THREE HEADS, EVERY CELL", ha="center", fontsize=10, color=MUTED, fontweight="bold")
heads = (("heatmap (1 value)", "likelihood that a fish\ncenter is in this cell", 39.5),
         ("offsets (8 values)", "(du, dv) from this cell to\neach of the 4 keypoints", 28),
         ("depth (4 values)", "log z of each of the\n4 keypoints", 16.5))
for t, b, y in heads:
    box(86, y, 26, 10, t, b, fc=C_HEAD, tsize=10.5, bsize=9)
    arrow(80.4, 37, 85.6, y + 5)

# 4. read-out
box(119, 19, 19.5, 31, "read out",
    "1. keep heatmap peaks\n    above 0.3: one per fish\n\n2. at each peak, cell +\n    offsets = (u, v) of the\n    4 keypoints\n\n3. depth gives z\n\n4. K turns (u, v, z)\n    into 3D points (mm)",
    fc=C_DEC, tsize=11, bsize=9)
for t, b, y in heads:
    arrow(112.4, y + 5, 118.6, 34.5, color=MUTED)
ax.add_patch(FancyArrowPatch((21.6, 14.8), (124, 18.6), arrowstyle="-|>", mutation_scale=16, lw=1.4, ls="--", color=MUTED,
                             connectionstyle="angle,angleA=0,angleB=90,rad=8", zorder=1))
ax.text(55, 15.9, "K is used only in the read-out step, not by the network", ha="center", fontsize=9, color=MUTED, style="italic")

# 5. output sketch
ax.add_patch(FancyBboxPatch((86, 0.8), 52.5, 12.2, boxstyle="round,pad=0.25,rounding_size=1.2", fc=C_OUT, ec=INK, lw=1.4))
ax.text(112, 12.2, "OUTPUT per fish: 4 keypoints, each (u, v, z), then 3D", ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK)
bx, by = 90, 5.6
ax.add_patch(Ellipse((bx + 14, by), 27, 4.6, fc="#fbcfe8", ec="#9d174d", lw=1.0, alpha=0.7, zorder=1))
pts = np.array([[bx + 1.0, by + 0.6], [bx + 9, by + 1.0], [bx + 19, by - 0.2], [bx + 26.5, by - 0.9]])
cx_, cy_ = pts.mean(0)
ax.plot(pts[:, 0], pts[:, 1], "-", color=INK, lw=1.6, zorder=3)
for p, c, r in zip(pts, KP, (-0.5, -0.5, 0.5, 0.5)):
    arrow(cx_, cy_ + 0.2, p[0], p[1], style="-|>", ls=":", color=MUTED, rad=r * 0.4, lw=1.3, z=2)
    ax.scatter(*p, s=75, c=c, ec="black", lw=1, zorder=4)
ax.scatter(cx_, cy_, s=120, marker="+", c=INK, lw=2.2, zorder=5)
ax.text(cx_, by - 4.0, "+ = center (heatmap peak); dotted arrows = offsets", ha="center", fontsize=8, color=MUTED)
for i, (n, c) in enumerate(zip(("snout tip", "mid-body", "caudal peduncle", "tail fork"), KP)):
    ax.scatter(124, 9.0 - i * 2.0, s=40, c=c, ec="black", lw=0.8)
    ax.text(125.6, 9.0 - i * 2.0, n, va="center", fontsize=8.8, color=INK)
arrow(131, 18.4, 131, 13.6)
ax.text(135.2, 16, "fork\nlength", fontsize=8.5, color=MUTED, ha="center", va="center")

OUT.mkdir(exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"fishnet_architecture.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print("wrote", OUT / "fishnet_architecture.png")
