"""Find frames where the calibration board is fully visible in both eyes, and describe where it sits.

Used by scripts/scan_board.py (scan a recording) and scripts/review_candidates.py (y/n review UI).
All detection is on the raw (unrectified) images, which is what calibration needs.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from atlantic_salmon_cv.zed_io import CorruptedFrame, SvoReader

BOARD_INNER = (11, 8)  # inner corners (cols, rows) of the 12x9-square, 15 mm DFOPTIX Q12-200-15 board
MIN_GAP = 15  # frames; candidates this close to an already decided frame are skipped as near-duplicates


def detect_corners(gray: np.ndarray, pattern=BOARD_INNER, flags: int = 0) -> np.ndarray | None:
    """All inner corners as (N, 2) in row-major order with the first corner top-left, or None."""
    ok, c = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
    if not ok:
        return None
    c = c.reshape(-1, 2)
    if (c[-1] - c[0]).sum() < 0:  # SB can return the grid rotated by 180 degrees
        c = c[::-1]
    return c


def water_tint(bgr: np.ndarray) -> float:
    """Mean blue / mean green. This tank's water is strongly yellow-green (about 0.1-0.15 underwater,
    0.7-1.0 in air), which lets us separate the underwater part of a recording. Heuristic for this setup."""
    return float(bgr[..., 0].mean() / max(bgr[..., 1].mean(), 1.0))


def board_features(corners: np.ndarray, gray: np.ndarray, pattern=BOARD_INNER) -> dict:
    """Where/how the board sits: centre, size, perspective tilt, in-plane rotation, sharpness."""
    g = corners.reshape(pattern[1], pattern[0], 2)
    tl, tr, bl, br = g[0, 0], g[0, -1], g[-1, 0], g[-1, -1]
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
    roi = gray[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1]
    return {
        "cx": float(corners[:, 0].mean()), "cy": float(corners[:, 1].mean()),
        "w": float((top + bottom) / 2), "h": float((left + right) / 2),
        # tilt_x > 0: left edge farther away (shorter); tilt_y > 0: top edge farther away (shorter)
        "tilt_x": float((right - left) / ((left + right) / 2)),
        "tilt_y": float((bottom - top) / ((top + bottom) / 2)),
        "angle": float(np.degrees(np.arctan2(*(tr - tl)[::-1]))),
        "sharp": float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size else 0.0,
        "bbox": [float(x0), float(y0), float(x1), float(y1)],
    }


def scan(path: Path, step: int, extra_frames=(), done=(), progress=None) -> list[dict]:
    """Detect the board in every `step`-th frame plus `extra_frames`, skipping frames in `done`.

    Returns one record per scanned frame: {"frame", "left", "right" (or None), "both", features..., "tint"}
    when the left eye has the full board, {"frame", "left": None} when not, {"frame", "corrupt": True}
    for corrupted frames.
    """
    reader = SvoReader(path)
    try:
        frames = sorted((set(range(0, reader.num_frames, step)) | set(extra_frames)) - set(done))
        out = []
        for n, i in enumerate(frames):
            if progress:
                progress(n, len(frames))
            try:
                left, right = reader.read_unrectified(i)
            except CorruptedFrame:
                out.append({"frame": i, "corrupt": True})
                continue
            gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
            cl = detect_corners(gl)
            if cl is None:
                out.append({"frame": i, "left": None})
                continue
            cr = detect_corners(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY))
            rec = {"frame": i, "left": np.round(cl, 1).tolist(),
                   "right": None if cr is None else np.round(cr, 1).tolist(), "both": cr is not None}
            rec.update(board_features(cl, gl))
            rec["tint"] = water_tint(left)
            out.append(rec)
        return out
    finally:
        reader.close()


def load_scan(path: Path) -> dict:
    if Path(path).exists():
        return json.loads(Path(path).read_text())
    return {"records": []}


def save_scan(path: Path, data: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data))


def _vec(rec: dict, width: int, height: int) -> np.ndarray:
    """Feature vector for diversity ordering: position, size, tilts (roughly equal scale)."""
    return np.array([rec["cx"] / width, rec["cy"] / height, 0.5 * np.log(rec["w"] / 150.0),
                     2.0 * rec["tilt_x"], 2.0 * rec["tilt_y"]])


def next_candidate(cands: list[dict], accepted: list[dict], decided_frames, width: int, height: int,
                   min_sharp_rel: float = 0.5) -> dict | None:
    """Most different candidate from everything accepted so far (greedy farthest-point order).

    cands: records with both eyes found. Skips frames within MIN_GAP of a decided frame and frames
    blurrier than min_sharp_rel x the median sharpness. With nothing accepted yet, starts with the sharpest.
    """
    if not cands:
        return None
    median_sharp = float(np.median([c["sharp"] for c in cands]))
    decided = np.array(sorted(decided_frames))
    pool = [c for c in cands
            if c["sharp"] >= min_sharp_rel * median_sharp
            and (decided.size == 0 or np.abs(decided - c["frame"]).min() > MIN_GAP)]
    if not pool:
        return None
    if not accepted:
        return max(pool, key=lambda c: c["sharp"])
    acc = np.stack([_vec(a, width, height) for a in accepted])
    return max(pool, key=lambda c: np.linalg.norm(acc - _vec(c, width, height), axis=1).min())
