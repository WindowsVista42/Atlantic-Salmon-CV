"""STUB: disabled for the first commit. Original code is commented out below; see git history for the plan."""

# """Checkerboard detection and stereo calibration (OpenCV pinhole + radial/tangential model)."""

# import json
# from dataclasses import dataclass
# from pathlib import Path

# import cv2
# import numpy as np


# @dataclass(frozen=True)
# class Board:
#     inner_cols: int
#     inner_rows: int
#     square_size_mm: float

#     @classmethod
#     def from_json(cls, path: Path) -> "Board":
#         d = json.loads(Path(path).read_text())
#         return cls(int(d["inner_cols"]), int(d["inner_rows"]), float(d["square_size_mm"]))

#     @property
#     def pattern_size(self) -> tuple[int, int]:
#         return (self.inner_cols, self.inner_rows)

#     def object_points(self) -> np.ndarray:
#         """3D corner coordinates in mm on the board plane (Z=0)."""
#         grid = np.zeros((self.inner_cols * self.inner_rows, 3), np.float32)
#         grid[:, :2] = np.mgrid[0 : self.inner_cols, 0 : self.inner_rows].T.reshape(-1, 2)
#         return grid * self.square_size_mm


# def find_corners(image: np.ndarray, board: Board) -> np.ndarray | None:
#     """Detect all inner corners (None if any are missing)."""
#     gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
#     found, corners = cv2.findChessboardCornersSB(
#         gray, board.pattern_size, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
#     )
#     return corners.astype(np.float32) if found else None


# def stereo_calibrate(
#     board: Board,
#     image_size: tuple[int, int],
#     left_pts: list[np.ndarray],
#     right_pts: list[np.ndarray],
# ) -> dict:
#     """Calibrate each camera, then solve for left->right extrinsics.

#     image_size is (width, height). Returns a JSON-serialisable dict.
#     """
#     obj = [board.object_points()] * len(left_pts)
#     rms_l, k_l, d_l, _, _ = cv2.calibrateCamera(obj, left_pts, image_size, None, None)
#     rms_r, k_r, d_r, _, _ = cv2.calibrateCamera(obj, right_pts, image_size, None, None)
#     rms, k_l, d_l, k_r, d_r, r, t, _, _ = cv2.stereoCalibrate(
#         obj, left_pts, right_pts, k_l, d_l, k_r, d_r, image_size,
#         flags=cv2.CALIB_USE_INTRINSIC_GUESS,
#         criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6),
#     )
#     return {
#         "image_size": list(image_size),
#         "num_pairs": len(left_pts),
#         "rms_left_mono": rms_l,
#         "rms_right_mono": rms_r,
#         "rms_stereo": rms,
#         "left": {"K": k_l.tolist(), "dist": d_l.ravel().tolist()},
#         "right": {"K": k_r.tolist(), "dist": d_r.ravel().tolist()},
#         "R": r.tolist(),
#         "T_mm": t.ravel().tolist(),
#         "baseline_mm": float(np.linalg.norm(t)),
#         "dist_order": "k1,k2,p1,p2,k3",
#     }


# def parse_zed_conf(path: Path) -> dict:
#     """Parse a ZED SN<serial>.conf (INI-like) into {section: {key: float}}.

#     Section names look like LEFT_CAM_FHD / RIGHT_CAM_FHD / STEREO.
#     """
#     out: dict[str, dict[str, float]] = {}
#     section = None
#     for line in Path(path).read_text().splitlines():
#         line = line.strip()
#         if not line or line.startswith(("#", ";")):
#             continue
#         if line.startswith("[") and line.endswith("]"):
#             section = line[1:-1]
#             out[section] = {}
#         elif "=" in line and section:
#             k, v = (s.strip() for s in line.split("=", 1))
#             try:
#                 out[section][k] = float(v)
#             except ValueError:
#                 pass
#     return out
