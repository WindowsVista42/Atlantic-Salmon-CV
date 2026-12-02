"""Draws version 3 of the fish skeleton model diagram to docs/model_architecture_v3.{png,svg}.

    uv run python scripts/make_architecture_diagram_v3.py

Version 3 gives the input its own cell, styled like the Final Output cell. Version 2 is kept as it was.

The three heads are drawn as maps over the same 160 x 90 grid, with one cell highlighted in each. The column of squares
beside each map shows how many values a cell holds. The input is a stylized fish shown as RGB, depth and validity mask.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parents[1] / "docs"
KP = ["#3b6bff", "#22c55e", "#ff9f1c", "#ef4444"]            # snout tip, mid-body, caudal peduncle, tail fork
INK, MUTED, GRID = "#1f2937", "#6b7280", "#9ca3af"
C_NET, C_STEP, C_OUT = "#e5e7eb", "#dcfce7", "#fce7f3"
COLS, ROWS = 16, 9                                           # drawn grid (the real one is 160 x 90)
HL = (9, 4)                                                  # the highlighted cell (column, row from the top)
TIMES = "×"

fig, ax = plt.subplots(figsize=(20, 11.5))
ax.set_xlim(0, 150); ax.set_ylim(0, 100); ax.axis("off")


# ---- helpers -------------------------------------------------------------------------------------------------------------
def box(x, y, w, h, title, body="", fc="white", tsize=11.5, bsize=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=INK, lw=1.4))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=INK, linespacing=1.3)
    if body:
        ax.text(x + w / 2, y + h - 5.0 - 2.4 * title.count("\n"), body, ha="center", va="top", fontsize=bsize, color=INK, linespacing=1.5)


def arrow(p, q, label=None, lw=1.8):
    """One arrow style everywhere; an optional italic label sits inline on the shaft."""
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=17, lw=lw, color=INK, zorder=2))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, label, ha="center", va="center", fontsize=9, color=MUTED, style="italic",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"), zorder=6)


def line(xs, ys, lw=1.8):
    ax.plot(xs, ys, color=INK, lw=lw, zorder=2, solid_capstyle="butt")


def heading(x, y, text):
    ax.text(x, y, text, ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK)


def blob(cx, cy, s, peak):
    yy, xx = np.mgrid[0:ROWS, 0:COLS]
    return peak * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s ** 2))


def grid(x, y, w, h, fc="white", heat=None, layers=1, d=(0.9, 0.8)):
    """A COLS x ROWS grid with its lower-left corner at (x, y); extra layers are stacked behind it (channels)."""
    cw, ch = w / COLS, h / ROWS
    for k in range(layers - 1, -1, -1):
        ox, oy = x + k * d[0], y + k * d[1]
        if heat is not None and k == 0:
            ax.imshow(heat, extent=(ox, ox + w, oy, oy + h), origin="upper", cmap="YlOrRd", vmin=0, vmax=1, zorder=3 + layers - k, aspect="auto")
        else:
            ax.add_patch(Rectangle((ox, oy), w, h, fc=fc, ec=INK, lw=1.0, zorder=3 + layers - k))
        if k == 0:
            for i in range(1, COLS): ax.plot([ox + i * cw] * 2, [oy, oy + h], color=GRID, lw=0.4, zorder=4 + layers)
            for j in range(1, ROWS): ax.plot([ox, ox + w], [oy + j * ch] * 2, color=GRID, lw=0.4, zorder=4 + layers)
            ax.add_patch(Rectangle((ox, oy), w, h, fc="none", ec=INK, lw=1.4, zorder=5 + layers))
            ax.add_patch(Rectangle((ox + HL[0] * cw, oy + h - (HL[1] + 1) * ch), cw, ch, fc="none", ec="black", lw=2.6, zorder=40))
    return oy + h - (HL[1] + 0.5) * ch                          # y of the highlighted cell's center


def values_column(x, yc, n, fc, label, label_y):
    """A column of n small squares: the values stored in one cell. Long columns are shown with a break."""
    s, pitch = 1.15, 1.35
    if n > 8:
        ys = [yc + (4 - 0.5) * pitch - i * pitch + 0.9 for i in range(4)] + [yc - (0.5) * pitch - i * pitch - 0.9 for i in range(4)]
        ax.text(x + s / 2, yc, "⋮", ha="center", va="center", fontsize=11, color=INK, zorder=11)
    else:
        ys = [yc + (n - 1) / 2 * pitch - i * pitch for i in range(n)]
    for y in ys:
        ax.add_patch(Rectangle((x, y - s / 2), s, s, fc=fc, ec=INK, lw=1.0, zorder=10))
    ax.text(x + s / 2, max(ys) + s / 2 + 1.1, label, ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)


def fish_polygon():
    """Side-view fish, snout at x = 0, tail tips at x = 25.8 (units). Returns the outline and the four keypoints."""
    xs = np.linspace(0, 19.5, 50)
    hw = (0.85 + 2.9 * np.sin(np.pi * xs / 21.0) ** 0.9) * np.minimum(1, np.sqrt(xs / 1.8))
    upper = np.column_stack([xs, hw]); lower = np.column_stack([xs[::-1], -hw[::-1]])
    tail = np.array([[25.8, 3.6], [23.2, 0.0], [25.8, -3.6]])
    outline = np.vstack([upper, tail, lower])
    keypoints = np.array([[0.1, 0.0], [10.5, 0.0], [19.5, 0.0], [23.2, 0.0]])
    return outline, keypoints


FISH, FISH_KP = fish_polygon()


def input_images(w=96, h=54):
    """Stylized RGB, depth and validity-mask images of the same fish (nothing here comes from the data)."""
    rng = np.random.default_rng(3)
    ang = np.deg2rad(-8)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    pts = (FISH - [12.9, 0]) @ R.T * 2.7 + [w / 2, h / 2]
    pts[:, 1] = h - pts[:, 1] if False else pts[:, 1]
    mask_img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask_img).polygon([(float(a), float(h - b)) for a, b in pts], fill=255)
    fish = np.asarray(mask_img.filter(ImageFilter.GaussianBlur(0.6)), float)[..., None] / 255
    yy, xx = np.mgrid[0:h, 0:w]
    bg = np.stack([22 + 6 * yy / h, 78 - 28 * yy / h, 88 - 24 * yy / h], -1) + rng.normal(0, 3, (h, w, 3))
    body = np.stack([176 - 50 * (yy / h), 190 - 45 * (yy / h), 196 - 40 * (yy / h)], -1)
    rgb = np.clip(bg * (1 - fish) + body * fish, 0, 255).astype(np.uint8)
    depth = 1.0 + 0.45 * xx / w + 0.12 * yy / h
    depth = depth * (1 - fish[..., 0]) + 0.62 * fish[..., 0]
    valid = np.ones((h, w), bool)
    for x0, y0, ww, hh in ((58, 6, 11, 8), (18, 38, 14, 6), (84, 0, 3, 54), (36, 20, 6, 5)):
        valid[y0:y0 + hh, x0:x0 + ww] = False
    col = plt.cm.viridis_r((depth - 0.5) / 1.1)[..., :3]
    col[~valid] = 0
    maskimg = np.where(valid[..., None], 1.0, 0.0).repeat(3, -1)
    return rgb, col, maskimg


# ---- title ---------------------------------------------------------------------------------------------------------------
ax.text(75, 99.4, "Fish Skeleton Model: From One RGB-D Frame to 3D Keypoints", ha="center", fontsize=17, fontweight="bold", color=INK)

# ---- row 1: input -> encoder -> feature pyramid -> feature map -----------------------------------------------------------
IN_BLUE = "#1e40af"                                              # the Input cell is styled like the Final Output cell
ax.add_patch(FancyBboxPatch((1.7, 67.9), 27.2, 27.4, boxstyle="round,pad=0.25,rounding_size=1.2", fc="#9ca3af", ec="none", zorder=0))      # shadow
ax.add_patch(FancyBboxPatch((0.8, 68.8), 27.2, 27.4, boxstyle="round,pad=0.25,rounding_size=1.2", fc="#eff6ff", ec=IN_BLUE, lw=3.0, zorder=1))
ax.add_patch(FancyBboxPatch((1.2, 90.4), 26.4, 5.0, boxstyle="round,pad=0.1,rounding_size=0.9", fc=IN_BLUE, ec="none", zorder=2))
ax.text(14.4, 92.9, f"Input (640 {TIMES} 360 {TIMES} 5)", color="white", ha="center", va="center", fontsize=11.5, fontweight="bold", zorder=3)
for (img, label), y in zip(zip(input_images(), ("RGB\n3 channels", "Depth in meters\n1 channel", "Depth-validity mask\n1 channel")), (83.4, 76.9, 70.4)):
    ax.imshow(img, extent=(2.2, 12.5, y, y + 5.8), origin="upper", zorder=3, aspect="auto")
    ax.add_patch(Rectangle((2.2, y), 10.3, 5.8, fc="none", ec=INK, lw=1.2, zorder=4))
    ax.text(13.5, y + 2.9, label, ha="left", va="center", fontsize=9.2, color=INK, linespacing=1.3, zorder=4)

box(33, 71.5, 20, 22.5, "ConvNeXt-Tiny\nEncoder", "Pretrained on ImageNet.\nThe first layer is widened\nto 5 channels; the depth\nweights start at zero.", fc=C_NET)
box(60, 71.5, 20, 22.5, "Feature Pyramid\n(FPN)", "Merges coarse and fine\nfeatures from strides\n4, 8, 16, and 32 into\none map at stride 4.", fc=C_NET)
arrow((29.2, 82.75), (32.6, 82.75)); arrow((53.3, 82.75), (59.6, 82.75)); arrow((80.3, 82.75), (87.6, 82.75))

heading(100, 95.4, f"Feature Map (160 {TIMES} 90 {TIMES} 128)")
yc_feat = grid(88, 75.8, 24, 13, fc="#dbeafe", layers=4)
values_column(115.9, yc_feat, 128, "#dbeafe", f"{TIMES}128", 0)
ax.text(123, 83, f"The highlighted cell is the same\nlocation in every map. The squares\nbeside each map are that cell's\nvalues, and {TIMES}N is how many.", ha="left", va="center",
        fontsize=10, color=INK, linespacing=1.45, bbox=dict(boxstyle="round,pad=0.6", fc="#fefce8", ec="#ca8a04", lw=1.2))

# ---- row 2: the three prediction maps ------------------------------------------------------------------------------------
heat = np.maximum(blob(HL[0], HL[1], 1.3, 1.0), blob(3, 6, 1.0, 0.8)) + 0.02
BUS = 67.0
line([100, 100], [75.2, BUS]); line([20, 100], [BUS, BUS])
MAPS = ((4, "Heatmap", 1, "#fdba74", f"{TIMES}1", "Fish center likelihood"),
        (42, "Offsets", 8, "#d1fae5", f"{TIMES}8", "Pixel offsets (du, dv)\nper keypoint"),
        (80, "Depth", 4, "#e9d5ff", f"{TIMES}4", "Depth (log z)\nper keypoint"))
for x, name, n, fc, vlabel, flow in MAPS:
    cx = x + 16
    heading(cx, 58.8, f"{name} (160 {TIMES} 90 {TIMES} {n})")
    if name == "Heatmap":
        yc = grid(x, 35, 32, 18, heat=heat)
        values_column(x + 33.6, yc, n, fc, vlabel, 37.4)
    elif name == "Offsets":
        yc = grid(x, 35, 32, 18, fc=fc, layers=4)
        values_column(x + 36.0, yc, n, fc, vlabel, 37.4)
    else:
        yc = grid(x, 35, 32, 18, fc=fc, layers=4)
        values_column(x + 36.0, yc, n, fc, vlabel, 37.4)
    arrow((cx, BUS), (cx, 60.9), f"3 {TIMES} 3 convolution head")
    arrow((cx, 33.6), (cx, 23.8), flow)

# ---- row 3: read-out steps ------------------------------------------------------------------------------------------------
STEPS = ((4, "1. Find the Peaks", "Keep the local maxima of the\nheatmap above 0.3. Each peak is\none fish, and its cell is used\nin the next two steps."),
         (42, "2. Read the Offsets", "At the peak cell, add the 8 offsets\nto the cell position. This gives\n(u, v) in pixels for each of the\n4 keypoints."),
         (80, "3. Read the Depth", "At the same cell, take the\nexponential of the 4 values.\nThis gives z in millimeters for\neach keypoint."))
for x, t, b in STEPS:
    box(x, 2, 32, 21, t, b, fc=C_STEP)
arrow((36.4, 12.5), (41.6, 12.5)); arrow((74.4, 12.5), (79.6, 12.5)); arrow((112.4, 12.5), (119.6, 12.5))
box(120, 2, 28, 21, "4. Back-Project to 3D", "The camera matrix K turns each\n(u, v, z) into a 3D point\n(x, y, z) in millimeters.\n\nFork length is the distance\nfrom snout tip to tail fork.", fc=C_STEP)

# ---- final output ---------------------------------------------------------------------------------------------------------
ax.add_patch(FancyBboxPatch((120.9, 30.1), 28, 33, boxstyle="round,pad=0.25,rounding_size=1.2", fc="#9ca3af", ec="none", zorder=0))     # shadow
ax.add_patch(FancyBboxPatch((120, 31), 28, 33, boxstyle="round,pad=0.25,rounding_size=1.2", fc=C_OUT, ec="#9d174d", lw=3.0, zorder=1))
ax.add_patch(FancyBboxPatch((120.4, 58.6), 27.2, 5.0, boxstyle="round,pad=0.1,rounding_size=0.9", fc="#9d174d", ec="none", zorder=2))
ax.text(134, 61.1, "Final Output", color="white", ha="center", va="center", fontsize=12.5, fontweight="bold", zorder=3)
ax.text(134, 56.6, "Four 3D keypoints (x, y, z)\nper fish", ha="center", va="top", fontsize=10, color=INK, linespacing=1.4, zorder=3)
S, OX, OY = 0.88, 122.4, 46.0                                   # the drawn fish: scale and position of its snout
ax.add_patch(Polygon(FISH * S + [OX, OY], closed=True, fc="#e5e7eb", ec="#6b7280", lw=1.4, zorder=2))
dorsal = np.array([[8.0, 3.0], [11.0, 5.0], [14.0, 2.9]]) * S + [OX, OY]
ax.add_patch(Polygon(dorsal, closed=True, fc="#d1d5db", ec="#6b7280", lw=1.2, zorder=2))
ax.add_patch(Circle((2.7 * S + OX, 0.95 * S + OY), 0.42, fc="white", ec=INK, lw=1.0, zorder=3))
ax.add_patch(Circle((2.8 * S + OX, 0.95 * S + OY), 0.18, fc=INK, ec="none", zorder=4))
kp = FISH_KP * S + [OX, OY]
ax.plot(kp[:, 0], kp[:, 1], "-", color=INK, lw=2.0, zorder=5)
for p, c in zip(kp, KP): ax.scatter(*p, s=150, c=c, ec="black", lw=1.4, zorder=6)
for i, (n, c) in enumerate(zip(("Snout tip", "Mid-body", "Caudal peduncle", "Tail fork"), KP)):
    ax.scatter(122.4 + (i % 2) * 12.6, 39.6 - (i // 2) * 2.5, s=55, c=c, ec="black", lw=0.9, zorder=4)
    ax.text(124.0 + (i % 2) * 12.6, 39.6 - (i // 2) * 2.5, n, va="center", fontsize=8.8, color=INK, zorder=4)
arrow((134, 23.8), (134, 30.4), "3D keypoints")

ax.set_xlim(0, 150); ax.set_ylim(0, 100)
OUT.mkdir(exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(OUT / f"model_architecture_v3.{ext}", dpi=170, bbox_inches="tight", facecolor="white")
print("wrote", OUT / "model_architecture_v3.png")
