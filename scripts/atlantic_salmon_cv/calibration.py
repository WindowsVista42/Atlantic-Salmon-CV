"""Stereo calibration of the ZED Mini with OpenCV's fisheye model (equidistant, k1..k4).

The ZED Mini's factory model is FISHEYE with 4 coefficients (see docs/zed-calibration-notes.md, E1), so we
fit the same model family. Object points are in mm, so translations come out in mm.
All image points must come from UNRECTIFIED images.
"""

from pathlib import Path

import cv2
import numpy as np

from atlantic_salmon_cv.board_scan import BOARD_INNER

SQUARE_MM = 15.0  # DFOPTIX Q12-200-15: 15 mm squares
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 200, 1e-8)
_BASE = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_RECOMPUTE_EXTRINSIC | cv2.CALIB_FIX_SKEW

# Model variants, from most to least constrained.
MODELS = {
    "A: pp fixed, k1,k2": _BASE | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4,
    "B: pp free, k1,k2": _BASE | cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K4,
    "C: pp free, k1..k4": _BASE,
}


def object_points(inner=BOARD_INNER, square_mm: float = SQUARE_MM) -> np.ndarray:
    """Board corners in mm on Z=0, row-major like the detections, shape (1, N, 3) float64."""
    cols, rows = inner
    grid = np.zeros((1, cols * rows, 3), np.float64)
    grid[0, :, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return grid


def initial_K(fx: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]], np.float64)


def _pts(points: list[np.ndarray]) -> list[np.ndarray]:
    return [np.asarray(p, np.float64).reshape(1, -1, 2) for p in points]


def calibrate_eye(points: list[np.ndarray], size: tuple[int, int], K0: np.ndarray, flags: int) -> dict:
    """Fit one camera. points: list of (N, 2) corner arrays; size: (width, height)."""
    obj = [object_points()] * len(points)
    K, D = K0.copy(), np.zeros((4, 1))
    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(obj, _pts(points), size, K, D, None, None, flags, CRITERIA)
    return {"rms": float(rms), "K": K, "D": D.ravel(), "rvecs": rvecs, "tvecs": tvecs}


def calibrate_stereo(left_pts, right_pts, size, left: dict, right: dict) -> dict:
    """Solve left->right R, T with both cameras' intrinsics held fixed (OpenCV convention:
    X_right = R @ X_left + T, so T[0] is about -baseline when the right camera is on the right)."""
    obj = [object_points()] * len(left_pts)
    out = cv2.fisheye.stereoCalibrate(
        obj, _pts(left_pts), _pts(right_pts), left["K"].copy(), left["D"].reshape(4, 1).copy(),
        right["K"].copy(), right["D"].reshape(4, 1).copy(), size, None, None,
        cv2.CALIB_FIX_INTRINSIC | cv2.CALIB_FIX_SKEW, CRITERIA)
    rms, R, T = out[0], out[5], out[6]
    return {"rms": float(rms), "R": R, "T": T.ravel(), "baseline_mm": float(np.linalg.norm(T))}


def fit(left_pts, right_pts, size, flags: int, fx0: float, cx0: float, cy0: float) -> dict:
    """Both eyes separately, then the stereo extrinsics. Returns per-eye dicts and the stereo dict."""
    K0 = initial_K(fx0, cx0, cy0)
    left = calibrate_eye(left_pts, size, K0, flags)
    right = calibrate_eye(right_pts, size, K0, flags)
    return {"left": left, "right": right, "stereo": calibrate_stereo(left_pts, right_pts, size, left, right)}


def view_errors(K: np.ndarray, D: np.ndarray, points: list[np.ndarray]) -> np.ndarray:
    """RMS reprojection error (px) per view with K, D fixed; the board pose of each view is re-solved.

    Works for views that were not used in the fit (held-out check)."""
    obj = object_points().reshape(-1, 3)
    errs = []
    for p in points:
        und = cv2.fisheye.undistortPoints(np.asarray(p, np.float64).reshape(-1, 1, 2), K, D.reshape(4, 1))
        ok, rvec, tvec = cv2.solvePnP(obj, und.reshape(-1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.fisheye.projectPoints(obj.reshape(-1, 1, 3), rvec, tvec, K, D.reshape(4, 1))
        errs.append(float(np.sqrt(((proj.reshape(-1, 2) - p) ** 2).sum(axis=1).mean())))
    return np.array(errs)


def distorted_angle(theta: np.ndarray, D: np.ndarray) -> np.ndarray:
    """OpenCV fisheye: theta_d = theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)."""
    t2 = theta ** 2
    return theta * (1 + D[0] * t2 + D[1] * t2 ** 2 + D[2] * t2 ** 3 + D[3] * t2 ** 4)


def write_opencv_yaml(path, size: tuple[int, int], K_left, D_left, K_right, D_right, R, T, *,
                      r_format: str = "rodrigues", d_format: str = "fisheye4", legacy_header: bool = True,
                      fisheye_keys: bool = True) -> None:
    """Write a calibration in the OpenCV FileStorage layout that the ZED SDK reads
    (`InitParameters.optional_opencv_calibration_file`): keys Size, K_LEFT, K_RIGHT, D_LEFT, D_RIGHT, R, T.

    D_* are the OpenCV-fisheye k1..k4, R and T the output of cv2.fisheye.stereoCalibrate (X_right = R X_left + T, so
    T[0] is negative; T in mm). The defaults are the format the round-trip test (scripts/calib_roundtrip.py, Stage 4a)
    showed the SDK reproduces the factory calibration with: fisheye distortion under D_LEFT_FE / D_RIGHT_FE, R as a
    rotation vector (a 3x3 matrix works too), legacy "%YAML:1.0" header. Without the _FE keys the SDK reads the
    distortion as a radial-tangential model; a T with T[0] > 0 makes it refuse to open. Other options kept for tests:
      r_format  "matrix" (3x3) | "rodrigues" (3x1 vector)
      d_format  "fisheye4"  [k1,k2,k3,k4]
                "slots14"   the SDK's own slot order [k1,k2,0,0,k3,k4,0,...] padded to 14
                "plain14"   [k1,k2,k3,k4,0,...] padded to 14
    fisheye_keys: write the distortion under D_LEFT_FE / D_RIGHT_FE instead of D_LEFT / D_RIGHT, which is how Stereolabs'
        own calibration tool (github.com/stereolabs/zed-opencv-calibration, `saveCalibOpenCV`) marks a fisheye model.
    legacy_header: OpenCV 5 writes "%YAML 1.2"; Stereolabs' example file starts "%YAML:1.0", which is used when True.
    """
    def dist(D) -> np.ndarray:
        k = np.asarray(D, np.float64).ravel()[:4]
        if d_format == "fisheye4":
            return k.reshape(1, 4)
        if d_format == "slots14":
            out = np.zeros(14); out[[0, 1, 4, 5]] = k
            return out.reshape(1, 14)
        if d_format == "plain14":
            out = np.zeros(14); out[:4] = k
            return out.reshape(1, 14)
        raise ValueError(d_format)

    R = np.asarray(R, np.float64).reshape(3, 3)
    r_out = R if r_format == "matrix" else cv2.Rodrigues(R)[0].reshape(3, 1)
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    fs.startWriteStruct("Size", cv2.FileNode_SEQ | cv2.FileNode_FLOW)
    fs.write("", int(size[0]))
    fs.write("", int(size[1]))
    fs.endWriteStruct()
    fs.write("K_LEFT", np.asarray(K_left, np.float64))
    fs.write("K_RIGHT", np.asarray(K_right, np.float64))
    fs.write("D_LEFT_FE" if fisheye_keys else "D_LEFT", dist(D_left))
    fs.write("D_RIGHT_FE" if fisheye_keys else "D_RIGHT", dist(D_right))
    fs.write("R", r_out)
    fs.write("T", np.asarray(T, np.float64).reshape(3, 1))
    fs.release()
    if legacy_header:
        text = Path(path).read_text()
        Path(path).write_text(text.replace("%YAML 1.2", "%YAML:1.0", 1))
