"""Draw what the fitted fisheye models do across the WHOLE image, including where there is no calibration data.

Usage:
    uv run python scripts/distortion_maps.py [--frames-dir data/acrylic_calib2]

Compares the factory (air) model with our models A and B (left eye). All models are drawn at the same focal length
(1025 px) and the same ray angles, so scale is normalized (the factory-vs-water magnification, 773 vs about 1025 px,
is not shown here); each model keeps its own principal point.
Writes to outputs/undistorted/:
    distortion_grid.png    straight grid lines as they appear in the RAW image under each model; second row exaggerates
                           the part due to k1..k4 (distance from the plain equidistant fisheye) 5x
    distortion_arrows.png  where two models disagree, as arrows (exaggerated 5x), at equal ray directions
    distortion_radial.png  contribution of k1..k4 in pixels versus ray angle, with the region the data covers shaded
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from atlantic_salmon_cv import calibration as cal
from atlantic_salmon_cv.paths import DATA_DIR, OUTPUTS_DIR
from export_undistorted import SIZE, fit_models

F_REF = 1025.0  # reference focal length (px) for turning ray angles into pixels; about the fitted fx
EXAGGERATE = 5.0
W, H = SIZE


def theta_from_theta_d(theta_d: float, D: np.ndarray) -> float:
    grid = np.linspace(0, 1.2, 4000)
    return float(np.interp(theta_d, cal.distorted_angle(grid, D), grid))


def raw_offset(delta: np.ndarray, f: float, D: np.ndarray, with_k: bool = True) -> np.ndarray:
    """Offsets (px, from the principal point) in the RAW image of points at offsets `delta` in the rectilinear
    (undistorted) image of focal length f. with_k=False: plain equidistant fisheye (all k = 0)."""
    r_ideal = np.hypot(delta[..., 0], delta[..., 1])
    theta = np.arctan(r_ideal / f)
    theta_d = cal.distorted_angle(theta, D) if with_k else theta
    scale = np.where(r_ideal > 0, f * theta_d / np.maximum(r_ideal, 1e-9), 1.0)
    return delta * scale[..., None]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--frames-dir", type=Path, default=DATA_DIR / "acrylic_calib2")
    p.add_argument("--pattern", default="water far*_unrect_left.png", help="left-eye files in --frames-dir to fit from")
    p.add_argument("--out", type=Path, default=OUTPUTS_DIR / "undistorted")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    m = fit_models(args.frames_dir, args.pattern)
    K_fac, D_fac = m["fac"]["left"]
    models = {
        "factory (air)": (K_fac, D_fac),
        "ours A": (m["fits"]["A"]["left"]["K"], m["fits"]["A"]["left"]["D"]),
        "ours B": (m["fits"]["B"]["left"]["K"], m["fits"]["B"]["left"]["D"]),
    }
    colors = {"factory (air)": "k", "ours A": "tab:blue", "ours B": "tab:orange"}

    # how far from the centre the calibration corners reach (distorted angle, then true angle), model B scale
    KB, DB = models["ours B"]
    radii = np.concatenate([np.hypot(c[:, 0] - KB[0, 2], c[:, 1] - KB[1, 2]) for c in m["pts"]["left"]])
    th_d_data = radii.max() / KB[0, 0]
    th_data = theta_from_theta_d(th_d_data, DB)
    th_d_corner = np.hypot(W / 2, H / 2) / KB[0, 0]
    th_corner = theta_from_theta_d(th_d_corner, DB)
    print(f"data reaches theta = {th_data:.3f} rad ({np.degrees(th_data):.1f} deg); image corner theta = {th_corner:.3f} rad ({np.degrees(th_corner):.1f} deg)")

    # ---- 1. grid ---------------------------------------------------------------------
    xs, ys = np.arange(-640, 641, 80.0), np.arange(-360, 361, 80.0)
    t = np.linspace(-1, 1, 200)
    fig, ax = plt.subplots(2, 3, figsize=(21, 9.5))
    for c, (name, (K, D)) in enumerate(models.items()):
        f, cx, cy = F_REF, K[0, 2], K[1, 2]   # same focal length for all models: same ray angles, same scale
        lines = [np.stack([np.full_like(t, x), t * 360], axis=-1) for x in xs] + \
                [np.stack([t * 640, np.full_like(t, y)], axis=-1) for y in ys]
        for r, row in enumerate(("as seen in the RAW image (x1)", f"k1..k4 part only, exaggerated {EXAGGERATE:g}x")):
            a = ax[r][c]
            for ln in lines:
                full = raw_offset(ln, f, D)
                if r == 0:
                    pts = full
                else:
                    base = raw_offset(ln, f, D, with_k=False)
                    pts = base + EXAGGERATE * (full - base)
                a.plot(cx + pts[:, 0], cy + pts[:, 1], color=colors[name], lw=0.9)
            a.add_patch(plt.Circle((cx, cy), f * th_d_data, fill=False, ls="--", color="green", lw=1.5))
            a.set_xlim(0, W); a.set_ylim(H, 0); a.set_aspect("equal")
            a.set_title(f"{name}  (f={f:.0f}, pp=({cx:.0f},{cy:.0f}))\n{row}", fontsize=9)
    fig.suptitle("Straight lines of a rectilinear image (same ray angles, 1025 px focal length for every model), drawn as each model "
                 "would see them in the raw image. Green dashed circle: where the calibration data reaches.", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.94], h_pad=3.0); fig.savefig(args.out / "distortion_grid.png", dpi=70); plt.close(fig)

    # ---- 2. arrows: where two models disagree, at equal ray directions ----------------------------
    names = list(models)
    pairs = [("ours A", "ours B"), ("ours A", "factory (air)"), ("ours B", "factory (air)")]
    theta = np.linspace(0.04, th_corner, 9)
    phi = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    TH, PH = np.meshgrid(theta, phi)
    pos = F_REF * TH
    px, py = pos * np.cos(PH), pos * np.sin(PH)
    fig, ax = plt.subplots(1, 3, figsize=(21, 5.6))
    for a, (m1, m2) in zip(ax, pairs):
        d = F_REF * (cal.distorted_angle(TH, models[m1][1]) - cal.distorted_angle(TH, models[m2][1]))  # px, radial
        q = a.quiver(W / 2 + px, H / 2 + py, EXAGGERATE * d * np.cos(PH), EXAGGERATE * d * np.sin(PH), np.abs(d),
                     angles="xy", scale_units="xy", scale=1, cmap="viridis", width=0.0025)
        a.add_patch(plt.Circle((W / 2, H / 2), F_REF * th_data, fill=False, ls="--", color="green", lw=1.5))
        a.set_xlim(0, W); a.set_ylim(H, 0); a.set_aspect("equal")
        a.set_title(f"{m1}  minus  {m2}\n(arrows exaggerated {EXAGGERATE:g}x; colour = true size in px)", fontsize=9)
        plt.colorbar(q, ax=a, fraction=0.04, label="px")
    fig.suptitle("Where two models place the same ray differently (k1..k4 part only, normalized to a 1025 px focal length). "
                 "Green dashed circle: data region.", fontsize=11)
    plt.tight_layout(); fig.savefig(args.out / "distortion_arrows.png", dpi=70); plt.close(fig)

    # ---- 3. radial profile ------------------------------------------------------------------------------------
    th = np.linspace(0, 0.9, 400)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for name, (K, D) in models.items():
        ax.plot(np.degrees(th), F_REF * (cal.distorted_angle(th, D) - th), color=colors[name], label=name, lw=2)
    ax.axvspan(0, np.degrees(th_data), color="green", alpha=0.12, label="calibration data reaches here")
    ax.axvline(np.degrees(th_corner), color="red", ls=":", label="image corner")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("true ray angle from the optical axis (degrees)")
    ax.set_ylabel("effect of k1..k4 at the image (px, 1025 px focal length)")
    ax.set_title("How far each model moves a point away from a plain equidistant fisheye")
    ax.grid(alpha=0.3); ax.legend()
    plt.tight_layout(); fig.savefig(args.out / "distortion_radial.png", dpi=90); plt.close(fig)

    inside = F_REF * (cal.distorted_angle(np.array([th_data]), models["ours A"][1]) - th_data)
    print("effect of k1..k4 at the data limit (px): " + ", ".join(
        f"{n} {float(F_REF * (cal.distorted_angle(np.array([th_data]), D) - th_data)[0]):+.2f}" for n, (K, D) in models.items()))
    print("effect of k1..k4 at the image corner (px): " + ", ".join(
        f"{n} {float(F_REF * (cal.distorted_angle(np.array([th_corner]), D) - th_corner)[0]):+.2f}" for n, (K, D) in models.items()))
    (args.out / "SOURCE.txt").write_text(str(args.frames_dir.resolve()))   # which folder these figures came from
    print("wrote distortion_grid.png, distortion_arrows.png, distortion_radial.png to", args.out)


if __name__ == "__main__":
    main()
