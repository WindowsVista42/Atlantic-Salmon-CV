"""Turn a ZED point cloud (H, W, 3, mm) plus its image into coloured points, and write/read them as PLY."""

import os
import time
from pathlib import Path

import numpy as np


def build_cloud(xyz_mm: np.ndarray, bgr: np.ndarray, *, min_mm: float = 200.0, max_mm: float = 3000.0,
                stride: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Points in METRES (x right, y down, z forward, left camera) and RGB uint8 colours, one per kept pixel.

    xyz_mm and bgr are the rectified left view, so pixel (v, u) of one is pixel (v, u) of the other. Pixels
    without depth and points outside [min_mm, max_mm] along z are dropped; stride keeps every n-th pixel."""
    pts = xyz_mm[::stride, ::stride].reshape(-1, 3)
    col = bgr[::stride, ::stride, ::-1].reshape(-1, 3)
    ok = np.isfinite(pts).all(axis=1) & (pts[:, 2] > min_mm) & (pts[:, 2] < max_mm)
    return (pts[ok] / 1000.0).astype(np.float32), np.ascontiguousarray(col[ok], dtype=np.uint8)


def save_ply(path: Path, pts_m: np.ndarray, rgb: np.ndarray) -> None:
    """Binary little-endian PLY with float32 xyz (metres) and uint8 rgb."""
    rec = np.empty(len(pts_m), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = pts_m[:, 0], pts_m[:, 1], pts_m[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(rec)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(rec.tobytes())


def save_live(path: Path, pts_m: np.ndarray, rgb: np.ndarray) -> None:
    """Write the cloud the live viewer shows (npz with `pts` metres float32 and `rgb` uint8). The file is replaced
    atomically so the viewer never reads a half-written one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, pts=pts_m.astype(np.float32), rgb=rgb)
    for _ in range(50):                       # on Windows the replace fails while the viewer has the file open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.02)
    os.replace(tmp, path)


def load_live(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as d:
        return d["pts"], d["rgb"]
