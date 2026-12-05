"""Write undistorted images for chosen frames: raw, factory (air) model, and our fitted models A and B.

Usage:
    uv run python scripts/export_undistorted.py [--frames 6690 1310 5180 2670] [--frames-dir data/acrylic_calib2]
                                                 [--camera own|common]

Re-fits models A and B (720p, fisheye, see calibration.py) from the corners in --frames-dir, then undistorts the
raw `_unrect` frames. Output camera:
    own     (default) each model's own K (its focal length and principal point), so scale and position near the image
            centre match the raw image for every model; what differs is only the distortion.
    common  one camera for all (fx = fy = --fx, centre 640x360), so every image has the same scale. Then the factory
            (air) image looks about 1.33x bigger, because its focal length (773 px) is the in-air one.
This is not the SDK's rectified geometry. Output (left and right eye): outputs/undistorted/
    <frame>_<raw|factory|A|B>_<left|right>.png   full resolution
    compare_<frame>_<left|right>.png             2x2 grid (raw, factory, A, B) with labels
Outside the region the calibration frames cover (about 40% of the way to the image corner) the undistortion is
extrapolated.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from atlantic_salmon_cv import calibration as cal
from atlantic_salmon_cv.board_scan import detect_corners
from atlantic_salmon_cv.paths import DATA_DIR, OUTPUTS_DIR

SIZE = (1280, 720)
CONF = Path("C:/ProgramData/Stereolabs/settings/SN15044540.conf")
DETECT = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY


def factory(eye: str) -> tuple[np.ndarray, np.ndarray]:
    """Factory (K, D) for the 720p mode from the SN conf; D is assumed to be OpenCV-fisheye k1..k4."""
    sec, vals, cur = f"{eye.upper()}_CAM_HD", {}, None
    for line in CONF.read_text().splitlines():
        line = line.strip()
        if line.startswith("["):
            cur = line[1:-1]
        elif "=" in line and cur == sec:
            k, v = line.split("=", 1)
            vals[k] = float(v)
    K = np.array([[vals["fx"], 0, vals["cx"]], [0, vals["fy"], vals["cy"]], [0, 0, 1]])
    return K, np.array([vals["k1"], vals["k2"], vals["k3"], vals["k4"]])


def fit_models(frames_dir: Path, pattern: str = "water far*_unrect_left.png") -> dict:
    """Corners from every `_unrect` pair in frames_dir, then models A and B (see calibration.MODELS).

    Returns {"pts": {eye: [corners]}, "fac": {eye: (K, D)}, "fits": {"A": fit, "B": fit}, "stem", "frames"}."""
    lefts = sorted(frames_dir.glob(pattern))
    if not lefts:
        raise SystemExit(f"no frames matching {pattern!r} in {frames_dir}")
    pts = {"left": [], "right": []}
    for lp in lefts:
        for eye in pts:
            img = cv2.imread(str(lp).replace("_left.png", f"_{eye}.png"))
            pts[eye].append(detect_corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), flags=DETECT))
    fac = {eye: factory(eye) for eye in pts}
    names = list(cal.MODELS)
    fits = {m: cal.fit(pts["left"], pts["right"], SIZE, cal.MODELS[names[i]], 1030.0,
                       fac["left"][0][0, 2], fac["left"][0][1, 2]) for i, m in enumerate(("A", "B"))}
    return {"pts": pts, "fac": fac, "fits": fits, "stem": lefts[0].name.rsplit("_", 3)[0], "n": len(lefts)}


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(out, text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--frames", type=int, nargs="+", default=[6690, 1310, 5180, 2670])
    p.add_argument("--frames-dir", type=Path, default=DATA_DIR / "acrylic_calib2")
    p.add_argument("--pattern", default="water far*_unrect_left.png", help="left-eye files in --frames-dir to fit from")
    p.add_argument("--camera", choices=("own", "common"), default="own")
    p.add_argument("--fx", type=float, default=1025.0, help="focal length of the common output camera")
    p.add_argument("--out", type=Path, default=OUTPUTS_DIR / "undistorted")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    m = fit_models(args.frames_dir, args.pattern)
    fac, fits, stem = m["fac"], m["fits"], m["stem"]
    print(f"fitted A and B from {m['n']} pairs")
    common = np.array([[args.fx, 0, SIZE[0] / 2], [0, args.fx, SIZE[1] / 2], [0, 0, 1]])
    for f in args.frames:
        for eye in ("left", "right"):
            raw = cv2.imread(str(args.frames_dir / f"{stem}_{f:06d}_unrect_{eye}.png"))
            if raw is None:
                raise SystemExit(f"missing frame {f} in {args.frames_dir}")
            versions = {"raw": raw}
            for name, (K, D) in (("factory", fac[eye]), ("A", (fits["A"][eye]["K"], fits["A"][eye]["D"])),
                                 ("B", (fits["B"][eye]["K"], fits["B"][eye]["D"]))):
                k_out = K if args.camera == "own" else common
                versions[name] = cv2.fisheye.undistortImage(raw, K, D.reshape(4, 1), None, k_out, SIZE)
            for name, img in versions.items():
                cv2.imwrite(str(args.out / f"{f:06d}_{name}_{eye}.png"), img)
            titles = {"raw": "raw (unrectified)", "factory": "factory (air) model", "A": "ours: A", "B": "ours: B"}
            tiles = [label(versions[k], f"{titles[k]}   frame {f} {eye}") for k in ("raw", "factory", "A", "B")]
            grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
            cv2.imwrite(str(args.out / f"compare_{f:06d}_{eye}.png"), grid)
    (args.out / "SOURCE.txt").write_text(str(args.frames_dir.resolve()))   # which folder these images came from
    print(f"wrote images to {args.out} (output camera: {args.camera})")


if __name__ == "__main__":
    main()
