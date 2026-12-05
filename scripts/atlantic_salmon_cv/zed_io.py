"""Reading ZED recordings (.svo/.svo2) via pyzed with random access."""

import os
from pathlib import Path

import numpy as np


def _import_sl():
    # Python 3.8+ doesn't search PATH for extension-module DLL dependencies on Windows.
    sdk_bin = Path(os.environ.get("ZED_SDK_ROOT_DIR", r"C:\Program Files (x86)\ZED SDK")) / "bin"
    if hasattr(os, "add_dll_directory") and sdk_bin.is_dir():
        os.add_dll_directory(str(sdk_bin))
    try:
        import pyzed.sl as sl
    except ImportError as e:
        raise SystemExit(
            "pyzed is not installed in this environment. Install it from the ZED SDK "
            "(see README: 'Installing pyzed')."
        ) from e
    return sl


class CorruptedFrame(RuntimeError):
    """The SDK reported CORRUPTED_FRAME for this frame (bad data in the recording); others may be fine."""


class SvoReader:
    """Random-access reader for an SVO. Depth is disabled; only left/right images are decoded.

    "Left" and "right" are as seen in the camera image (ZED convention). Frames are BGR uint8.
    """

    def __init__(
        self,
        path: Path,
        *,
        disable_self_calib: bool = True,
        calibration_file: Path | None = None,
        depth_mode: str = "NONE",
    ):
        """disable_self_calib: skip the SDK's open()-time self-calibration (repeatable parameters).
        calibration_file: OpenCV YAML replacing the factory calibration (see docs/zed-calibration-notes.md).
        depth_mode: name of an sl.DEPTH_MODE member (e.g. "NEURAL"); "NONE" decodes images only.
        """
        sl = _import_sl()
        self._sl = sl
        self.path = Path(path)
        init = sl.InitParameters()
        init.set_from_svo_file(str(self.path))
        init.svo_real_time_mode = False
        init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode)
        init.coordinate_units = sl.UNIT.MILLIMETER  # calibration readbacks (baseline, depth) in mm
        init.camera_disable_self_calib = disable_self_calib
        if calibration_file is not None:
            init.optional_opencv_calibration_file = str(calibration_file)
        self._cam = sl.Camera()
        status = self._cam.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Failed to open {self.path}: {status}")
        cfg = self._cam.get_camera_information().camera_configuration
        self.serial = int(self._cam.get_camera_information().serial_number)
        self.fps = float(cfg.fps)
        self.width = cfg.resolution.width
        self.height = cfg.resolution.height
        self.num_frames = self._cam.get_svo_number_of_frames()
        self._runtime = sl.RuntimeParameters()
        self._left, self._right = sl.Mat(), sl.Mat()
        self._pos: int | None = None  # index of the frame currently held by the camera

    def _grab(self, index: int) -> int:
        """Make `index` the current frame (seeking only when needed) and return the clamped index."""
        sl = self._sl
        index = max(0, min(self.num_frames - 1, index))
        if self._pos is None or index not in (self._pos, self._pos + 1):
            self._cam.set_svo_position(index)
            self._pos = None
        if index != self._pos:
            status = self._cam.grab(self._runtime)
            if status != sl.ERROR_CODE.SUCCESS:
                self._pos = None  # SDK position is unknown after a failed grab; reseek next time
                if status == sl.ERROR_CODE.CORRUPTED_FRAME:
                    raise CorruptedFrame(f"frame {index} is corrupted in the recording")
                raise RuntimeError(f"grab failed at frame {index}: {status}")
            self._pos = index
        return index

    def _retrieve(self, left_view, right_view) -> tuple[np.ndarray, np.ndarray]:
        self._cam.retrieve_image(self._left, left_view)
        self._cam.retrieve_image(self._right, right_view)
        # BGRA -> BGR, copied so the Mat buffers can be reused
        return self._left.get_data()[:, :, :3].copy(), self._right.get_data()[:, :, :3].copy()

    def read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the RECTIFIED (left_bgr, right_bgr) for a frame index."""
        self._grab(index)
        return self._retrieve(self._sl.VIEW.LEFT, self._sl.VIEW.RIGHT)

    def read_unrectified(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the raw, UNRECTIFIED (left_bgr, right_bgr). Use these for calibration."""
        self._grab(index)
        return self._retrieve(self._sl.VIEW.LEFT_UNRECTIFIED, self._sl.VIEW.RIGHT_UNRECTIFIED)

    def read_depth(self, index: int) -> np.ndarray:
        """Depth map in mm (float32, HxW, NaN/inf where invalid). Needs depth_mode != "NONE"."""
        sl = self._sl
        self._grab(index)
        depth = sl.Mat()
        self._cam.retrieve_measure(depth, sl.MEASURE.DEPTH)
        return depth.get_data().copy()

    def export_png_pairs(self, index: int, out_dir: Path) -> str:
        """Save rectified (`<rec>_<frame>_{left,right}.png`) and raw (`..._unrect_{left,right}.png`) pairs.

        Returns "saved", or "exists" if any of the four files is already there (nothing is overwritten)."""
        stem = f"{self.path.stem}_{index:06d}"
        images = {}
        for suffix, (left, right) in (("", self.read(index)), ("_unrect", self.read_unrectified(index))):
            images[Path(out_dir) / f"{stem}{suffix}_left.png"] = left
            images[Path(out_dir) / f"{stem}{suffix}_right.png"] = right
        if any(p.exists() for p in images):
            return "exists"
        import cv2
        for p, img in images.items():
            cv2.imwrite(str(p), img)
        return "saved"

    def read_xyz(self, index: int) -> np.ndarray:
        """Point cloud (H, W, 3) float32 in mm for the rectified left view (x right, y down, z forward,
        left camera frame); NaN/inf where invalid. Needs depth_mode != "NONE"."""
        sl = self._sl
        self._grab(index)
        xyz = sl.Mat()
        self._cam.retrieve_measure(xyz, sl.MEASURE.XYZ)
        return xyz.get_data()[:, :, :3].copy()

    def calibration(self) -> dict:
        """Calibration the SDK is using right now, raw (unrectified) and rectified, in mm / pixels.

        'raw' is what a calibration YAML must reproduce; 'rectified' is what the rectified views
        and depth use. Distortion is the SDK's [k1,k2,p1,p2,k3,k4,k5,k6,s1..s4].
        """
        cfg = self._cam.get_camera_information().camera_configuration

        def cam(c) -> dict:
            return {
                "fx": c.fx, "fy": c.fy, "cx": c.cx, "cy": c.cy,
                "disto": list(c.disto),
                "distortion_model": c.lens_distortion_model.name,
                "image_size": (c.image_size.width, c.image_size.height),
            }

        def stereo(p) -> dict:
            t = p.stereo_transform
            return {
                "left": cam(p.left_cam),
                "right": cam(p.right_cam),
                "baseline_mm": p.get_camera_baseline(),
                "R": t.get_rotation_matrix().r.tolist(),
                "T_mm": list(t.get_translation().get()),
            }

        return {
            "raw": stereo(cfg.calibration_parameters_raw),
            "rectified": stereo(cfg.calibration_parameters),
        }

    def close(self) -> None:
        self._cam.close()
