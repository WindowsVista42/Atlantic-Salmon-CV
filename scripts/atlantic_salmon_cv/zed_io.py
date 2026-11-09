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


class SvoReader:
    """Random-access reader for an SVO. Depth is disabled; only left/right images are decoded.

    "Left" and "right" are as seen in the camera image (ZED convention). Frames are BGR uint8.
    """

    def __init__(self, path: Path):
        sl = _import_sl()
        self._sl = sl
        self.path = Path(path)
        init = sl.InitParameters()
        init.set_from_svo_file(str(self.path))
        init.svo_real_time_mode = False
        init.depth_mode = sl.DEPTH_MODE.NONE
        self._cam = sl.Camera()
        status = self._cam.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Failed to open {self.path}: {status}")
        cfg = self._cam.get_camera_information().camera_configuration
        self.fps = float(cfg.fps)
        self.width = cfg.resolution.width
        self.height = cfg.resolution.height
        self.num_frames = self._cam.get_svo_number_of_frames()
        self._runtime = sl.RuntimeParameters()
        self._left, self._right = sl.Mat(), sl.Mat()
        self._pos: int | None = None  # index of the frame currently held by the camera

    def read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (left_bgr, right_bgr) for a frame index, seeking only when needed."""
        sl = self._sl
        index = max(0, min(self.num_frames - 1, index))
        if self._pos is None or index not in (self._pos, self._pos + 1):
            self._cam.set_svo_position(index)
            self._pos = None
        if index != self._pos:
            status = self._cam.grab(self._runtime)
            if status != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f"grab failed at frame {index}: {status}")
            self._pos = index
        self._cam.retrieve_image(self._left, sl.VIEW.LEFT)
        self._cam.retrieve_image(self._right, sl.VIEW.RIGHT)
        # BGRA -> BGR, copied so the Mat buffers can be reused
        return self._left.get_data()[:, :, :3].copy(), self._right.get_data()[:, :, :3].copy()

    def close(self) -> None:
        self._cam.close()
