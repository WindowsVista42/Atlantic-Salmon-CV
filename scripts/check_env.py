"""Sanity-check the local environment (Python, OpenCV, ffmpeg, NVIDIA/CUDA, pyzed)."""

import platform
import shutil
import subprocess
import sys


def _check_python():
    return True, f"{platform.python_version()} ({platform.system()} {platform.release()})"


def _check_opencv():
    import cv2

    return True, cv2.__version__


def _check_ffmpeg():
    path = shutil.which("ffmpeg")
    return bool(path), path or "not on PATH"


def _check_nvidia():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False, "nvidia-smi not on PATH"
    out = subprocess.run(
        [exe, "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    return out.returncode == 0, out.stdout.strip() or out.stderr.strip()


def _check_nvcc():
    exe = shutil.which("nvcc")
    if not exe:
        return False, "nvcc not on PATH (CUDA toolkit; only needed if the ZED SDK asks for it)"
    out = subprocess.run([exe, "--version"], capture_output=True, text=True)
    return out.returncode == 0, out.stdout.strip().splitlines()[-1]


def _check_pyzed():
    from atlantic_salmon_cv.zed_io import _import_sl

    sl = _import_sl()
    return True, f"ZED SDK {sl.Camera.get_sdk_version()}"


CHECKS = [
    ("Python", _check_python),
    ("OpenCV", _check_opencv),
    ("ffmpeg", _check_ffmpeg),
    ("NVIDIA driver", _check_nvidia),
    ("CUDA toolkit (nvcc)", _check_nvcc),
    ("pyzed / ZED SDK", _check_pyzed),
]


def main() -> int:
    failed = 0
    for name, fn in CHECKS:
        try:
            ok, detail = fn()
        except Exception as e:  # noqa: BLE001 - report any failure, don't crash the checker
            ok, detail = False, f"{type(e).__name__}: {e}"
        failed += not ok
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
