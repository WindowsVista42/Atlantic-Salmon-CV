"""Stage 4a: which OpenCV-YAML format does the ZED SDK accept? Round-trip the FACTORY calibration through it.

Usage:
    uv run python scripts/calib_roundtrip.py [recording.svo2] [--frame 3000] [--header 1.0|1.2]

For every combination of the unresolved format details this writes the SDK's own factory raw calibration as a YAML,
opens the recording with it (`optional_opencv_calibration_file`, self-calibration off) and compares the SDK's
read-back with the factory read-back. A format "works" when
  (1) the file is accepted and the read-back equals factory (raw K, distortion model and coefficients, baseline, R, T,
      rectified K) and the rectified image is identical, AND
  (2) a control file, the same but with fx and fy of both cameras 5% larger, makes the read-back follow (so the file is
      really being applied and not silently ignored).
Details tried: R as 3x3 or Rodrigues vector; the left-to-right transform as Stereolabs' own tool writes it or fully
inverted (T[0] about -baseline in both); fisheye distortion (4 numbers) under D_LEFT/D_RIGHT or under the keys
Stereolabs' tool uses for fisheye, D_LEFT_FE/D_RIGHT_FE. (First run: the SDK's own signs, T[0] > 0, were refused to
open; 14-number distortion formats were read as a radial-tangential model.) Results go to outputs/calibration/roundtrip/results.csv.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from atlantic_salmon_cv.calibration import write_opencv_yaml
from atlantic_salmon_cv.paths import DATA_DIR, OUTPUTS_DIR
from atlantic_salmon_cv.zed_io import SvoReader

OUT = OUTPUTS_DIR / "calibration" / "roundtrip"


def readback(svo: Path, frame: int, calibration_file: Path | None):
    """(calibration dict, rectified left image) as the SDK reports them, or an error string."""
    try:
        r = SvoReader(svo, calibration_file=calibration_file)
    except Exception as e:                       # SvoReader raises when the SDK refuses to open
        return None, f"{type(e).__name__}: {e}"
    try:
        return r.calibration(), r.read(frame)[0]
    finally:
        r.close()


def K_of(c: dict) -> np.ndarray:
    return np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])


def fisheye_k(c: dict) -> np.ndarray:
    d = np.asarray(c["disto"])
    return d[[0, 1, 4, 5]]


def compare(cal: dict, base: dict) -> dict:
    out = {"model": cal["raw"]["left"]["distortion_model"]}
    out["d_fx"] = max(abs(cal["raw"][e]["fx"] - base["raw"][e]["fx"]) for e in ("left", "right"))
    out["d_c"] = max(abs(cal["raw"][e][k] - base["raw"][e][k]) for e in ("left", "right") for k in ("cx", "cy"))
    out["d_disto"] = max(float(np.abs(np.asarray(cal["raw"][e]["disto"]) - np.asarray(base["raw"][e]["disto"])).max()) for e in ("left", "right"))
    out["d_baseline"] = abs(cal["raw"]["baseline_mm"] - base["raw"]["baseline_mm"])
    out["d_T"] = float(np.abs(np.asarray(cal["raw"]["T_mm"]) - np.asarray(base["raw"]["T_mm"])).max())
    out["d_R"] = float(np.abs(np.asarray(cal["raw"]["R"]) - np.asarray(base["raw"]["R"])).max())
    out["d_rect_fx"] = abs(cal["rectified"]["left"]["fx"] - base["rectified"]["left"]["fx"])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("svo", type=Path, nargs="?", default=DATA_DIR / "Calibrations and Video 10_30_2026" / "water far acrylyc box.svo2")
    p.add_argument("--frame", type=int, default=3000)
    p.add_argument("--header", choices=("1.0", "1.2"), default="1.0", help="YAML header style (1.0 = '%%YAML:1.0' as in Stereolabs' example)")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    base, base_img = readback(args.svo, args.frame, None)
    raw = base["raw"]
    size = (raw["left"]["image_size"][0], raw["left"]["image_size"][1])
    print(f"factory read-back: {size}, model {raw['left']['distortion_model']}, fx {raw['left']['fx']:.3f}, baseline {raw['baseline_mm']:.4f} mm, "
          f"T {np.round(raw['T_mm'], 4).tolist()}", flush=True)
    R_sdk = np.asarray(raw["R"]); T_sdk = np.asarray(raw["T_mm"])
    # "stereolabs": what Stereolabs' own tool does (zed-opencv-calibration, StereoCalib::setFrom): rotation vector of the
    # SDK's stereo_transform as is, translation with only the x sign flipped. "inverse": the full inverse transform.
    # ("sdk", the SDK's own signs, was rejected by the SDK in the first run.)
    transforms = {"stereolabs": (R_sdk, np.array([-T_sdk[0], T_sdk[1], T_sdk[2]])), "inverse": (R_sdk.T, -R_sdk.T @ T_sdk)}

    rows = []
    for conv, (R, T) in transforms.items():
        for r_fmt in ("matrix", "rodrigues"):
            for d_fmt, fe_keys in (("fisheye4", True), ("fisheye4", False)):
                row = {"transform": conv, "R": r_fmt, "D": d_fmt, "FE keys": fe_keys}
                variants = {}
                for tag, scale in (("exact", 1.0), ("control", 1.05)):
                    K_l, K_r = K_of(raw["left"]).copy(), K_of(raw["right"]).copy()
                    for K in (K_l, K_r):
                        K[0, 0] *= scale; K[1, 1] *= scale
                    f = OUT / f"{conv}_{r_fmt}_{d_fmt}{'_FE' if fe_keys else ''}_{tag}.yml"
                    write_opencv_yaml(f, size, K_l, fisheye_k(raw["left"]), K_r, fisheye_k(raw["right"]), R, T,
                                      r_format=r_fmt, d_format=d_fmt, legacy_header=args.header == "1.0", fisheye_keys=fe_keys)
                    cal, img = readback(args.svo, args.frame, f)
                    variants[tag] = (cal, img)
                cal, img = variants["exact"]
                if cal is None:
                    row.update(accepted="NO", note=str(img)[:80])
                else:
                    row.update(accepted="yes", **compare(cal, base))
                    row["rect_img_diff"] = int(np.abs(img.astype(int) - base_img.astype(int)).max())
                    cc, _ = variants["control"]
                    row["control_fx_ratio"] = (cc["raw"]["left"]["fx"] / raw["left"]["fx"]) if cc is not None else float("nan")
                rows.append(row)
                print(row, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    ok = df[(df.get("accepted") == "yes") & (df.get("d_fx", 9) < 1e-3) & (df.get("d_disto", 9) < 1e-5) & (df.get("d_T", 9) < 1e-2)
            & (df.get("rect_img_diff", 255) == 0) & ((df.get("control_fx_ratio", 0) - 1.05).abs() < 1e-3)]
    print("\nformats that reproduce the factory result AND follow the control:\n", ok if len(ok) else "none")


if __name__ == "__main__":
    main()
