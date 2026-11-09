"""STUB: disabled for the first commit. Original code is commented out below; see git history for the plan."""

# """Stereo-calibrate from extracted left/right checkerboard frames.

# Only pairs where ALL inner corners are detected in BOTH images are used.

# Example:
#     uv run python scripts/calibrate_stereo.py outputs/frames/case3_far --conf data/zed_calibration/SN12345.conf
# """

# import argparse
# import json
# from pathlib import Path

# import cv2
# from tqdm import tqdm

# from atlantic_salmon_cv.calibration import Board, find_corners, parse_zed_conf, stereo_calibrate
# from atlantic_salmon_cv.paths import CONFIGS_DIR, OUTPUTS_DIR


# def main() -> None:
#     p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
#     p.add_argument("frames", type=Path, nargs="+", help="Frame dir(s) containing left/ and right/")
#     p.add_argument("--board", type=Path, default=CONFIGS_DIR / "board.json")
#     p.add_argument("--out", type=Path, help="Output JSON (default: outputs/calibration/<name>.json)")
#     p.add_argument("--conf", type=Path, help="ZED SN<serial>.conf to print a factory comparison")
#     args = p.parse_args()

#     board = Board.from_json(args.board)
#     print(f"Board: {board}")
#     left_pts, right_pts, used, size = [], [], [], None
#     skipped = 0
#     for d in args.frames:
#         for lp in tqdm(sorted((d / "left").glob("*.png")), desc=d.name):
#             rp = d / "right" / lp.name
#             if not rp.exists():
#                 continue
#             li, ri = cv2.imread(str(lp)), cv2.imread(str(rp))
#             size = (li.shape[1], li.shape[0])
#             lc, rc = find_corners(li, board), find_corners(ri, board)
#             if lc is None or rc is None:
#                 skipped += 1
#                 continue
#             left_pts.append(lc)
#             right_pts.append(rc)
#             used.append(f"{d.name}/{lp.name}")
#     print(f"{len(left_pts)} usable pairs, {skipped} skipped (corners missing in an image)")
#     if len(left_pts) < 10:
#         raise SystemExit("Too few usable pairs to calibrate (need ~10+, ideally 30+).")

#     result = stereo_calibrate(board, size, left_pts, right_pts)
#     result["board"] = board.__dict__
#     result["frames_used"] = used
#     out = args.out or OUTPUTS_DIR / "calibration" / f"{'+'.join(d.name for d in args.frames)}.json"
#     out.parent.mkdir(parents=True, exist_ok=True)
#     out.write_text(json.dumps(result, indent=2))

#     k = result["left"]["K"]
#     print(f"RMS reprojection error (stereo): {result['rms_stereo']:.3f} px")
#     print(f"Baseline: {result['baseline_mm']:.2f} mm")
#     print(f"Left  K: fx={k[0][0]:.1f} fy={k[1][1]:.1f} cx={k[0][2]:.1f} cy={k[1][2]:.1f}")
#     print(f"Left  dist (k1,k2,p1,p2,k3): {[round(x, 4) for x in result['left']['dist']]}")
#     print(f"Right dist (k1,k2,p1,p2,k3): {[round(x, 4) for x in result['right']['dist']]}")
#     if args.conf:
#         print("\nFactory values from", args.conf.name)
#         for section, vals in parse_zed_conf(args.conf).items():
#             print(f"  [{section}] " + ", ".join(f"{k}={v:g}" for k, v in vals.items()))
#     print(f"Wrote {out}")


# if __name__ == "__main__":
#     main()
