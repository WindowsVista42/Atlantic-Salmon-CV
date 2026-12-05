"""Find frames where the calibration board is fully visible in both eyes, and describe where it sits.

Used by scripts/scan_board.py (scan a recording) and scripts/review_candidates.py (y/n review UI).
All detection is on the raw (unrectified) images, which is what calibration needs.
"""

import json
import re
from pathlib import Path

import cv2
import numpy as np

from atlantic_salmon_cv.zed_io import CorruptedFrame, SvoReader

BOARD_INNER = (11, 8)  # inner corners (cols, rows) of the 12x9-square, 15 mm DFOPTIX Q12-200-15 board
MIN_GAP = 15  # frames; candidates this close to an already decided frame are skipped as near-duplicates


def frame_number(path: Path) -> int:
    """Frame number of `<recording>_<frame>[_unrect]_<left|right>.png`; the recording name may contain underscores."""
    return int(re.search(r"_(\d+)(?:_unrect)?_(?:left|right)\.png$", Path(path).name).group(1))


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


# ---- automatic selection for good image coverage -----------------------------------------------------------------

def corner_cells(rec: dict, width: int, height: int, grid_cols: int) -> set[int]:
    """Indices of the grid cells (grid_cols x rows, 16:9-style rows) that contain at least one board corner."""
    rows = max(1, round(grid_cols * height / width))
    pts = np.asarray(rec["left"], float)
    ix = np.clip((pts[:, 0] / width * grid_cols).astype(int), 0, grid_cols - 1)
    iy = np.clip((pts[:, 1] / height * rows).astype(int), 0, rows - 1)
    return set((iy * grid_cols + ix).tolist())


def cell_centre_radius(cell: int, width: int, height: int, grid_cols: int) -> float:
    """Distance of a grid cell's centre from the image centre, 0 (centre) to 1 (corner)."""
    rows = max(1, round(grid_cols * height / width))
    gy, gx = divmod(cell, grid_cols)
    x, y = (gx + 0.5) / grid_cols * width, (gy + 0.5) / rows * height
    return float(np.hypot(x - width / 2, y - height / 2) / np.hypot(width / 2, height / 2))


def select_frames(cands: list[dict], width: int, height: int, *, n_max: int = 40, n_min: int = 20,
                  grid_cols: int = 32, min_new_cells: int = 3, tilt_weight: float = 2.0,
                  tilt_mag_weight: float = 1.0, scale_weight: float = 1.0, edge_weight: float = 2.0,
                  min_gap: int = 30, min_sharp_rel: float = 0.5) -> list[dict]:
    """Pick frames that spread the board over the image without oversampling any one place.

    Greedy. Each step takes the candidate with the best score:
      new coverage   image-grid cells (grid_cols wide) with no corner yet that this frame adds; each cell counts
                     1 + edge_weight x (its distance from the image centre, 0 at the centre .. 1 at the corner),
                     so new coverage far from the centre is worth more
      tilt           100 x tilt_weight x (how different its tilt (left/right, up/down perspective) is from the
                     nearest chosen frame), plus 100 x tilt_mag_weight x its tilt size (prefers strongly tilted views)
      distance       100 x scale_weight x |log board-size ratio| to the nearest chosen frame
      sharpness      a small bonus (up to 1) for sharper frames
    Frames within `min_gap` frames of a chosen one are skipped. Once the best frame adds fewer than
    `min_new_cells` new cells, coverage is saturated: the pick stops if at least `n_min` frames are chosen,
    otherwise it fills up to `n_min` with the most different frames (position, tilt, distance; plus the same
    tilt-size and edge preferences).
    cands: records with both eyes found. Returns [{"rec", "gain" (new cells), "phase" ("coverage"|"fill")}].
    """
    if not cands:
        return []
    med = float(np.median([c["sharp"] for c in cands]))
    pool = [c for c in cands if c["sharp"] >= min_sharp_rel * med]
    cells = {c["frame"]: corner_cells(c, width, height, grid_cols) for c in pool}
    rad: dict[int, float] = {}
    for cs in cells.values():
        for cell in cs:
            if cell not in rad:
                rad[cell] = cell_centre_radius(cell, width, height, grid_cols)
    tilt = {c["frame"]: np.array([c["tilt_x"], c["tilt_y"]]) for c in pool}
    logw = {c["frame"]: float(np.log(c["w"])) for c in pool}
    pos = {c["frame"]: np.array([c["cx"] / width, c["cy"] / height]) for c in pool}
    centre_r = {c["frame"]: float(np.hypot(c["cx"] - width / 2, c["cy"] - height / 2) / np.hypot(width / 2, height / 2))
                for c in pool}
    chosen: list[dict] = []
    covered: set[int] = set()
    while len(chosen) < n_max:
        taken = {s["rec"]["frame"] for s in chosen}
        taken_arr = np.array(sorted(taken))
        rest = [c for c in pool if c["frame"] not in taken
                and (taken_arr.size == 0 or np.abs(taken_arr - c["frame"]).min() > min_gap)]
        if not rest:
            break
        new = {c["frame"]: len(cells[c["frame"]] - covered) for c in rest}
        new_w = {c["frame"]: sum(1.0 + edge_weight * rad[x] for x in cells[c["frame"]] - covered) for c in rest}
        d_tilt, d_scale, d_pos = {}, {}, {}
        for c in rest:
            f = c["frame"]
            if chosen:
                d_tilt[f] = min(float(np.linalg.norm(tilt[s["rec"]["frame"]] - tilt[f])) for s in chosen)
                d_scale[f] = min(abs(logw[s["rec"]["frame"]] - logw[f]) for s in chosen)
                d_pos[f] = min(float(np.linalg.norm(pos[s["rec"]["frame"]] - pos[f])) for s in chosen)
            else:
                d_tilt[f] = d_scale[f] = d_pos[f] = 0.0
        tilt_terms = {f: 100.0 * tilt_weight * d_tilt[f] + 100.0 * scale_weight * d_scale[f]
                      + 100.0 * tilt_mag_weight * float(np.linalg.norm(tilt[f])) for f in new}
        if max(new.values()) >= min_new_cells or not chosen:
            pick = max(rest, key=lambda c: new_w[c["frame"]] + tilt_terms[c["frame"]]
                       + min(c["sharp"] / med, 2.0) / 2.0)
            phase = "coverage"
        elif len(chosen) < n_min:
            pick = max(rest, key=lambda c: 30.0 * d_pos[c["frame"]] + tilt_terms[c["frame"]]
                       + 10.0 * edge_weight * centre_r[c["frame"]])
            phase = "fill"
        else:
            break
        chosen.append({"rec": pick, "gain": new[pick["frame"]], "phase": phase})
        covered |= cells[pick["frame"]]
    return chosen


def coverage_stats(recs: list[dict], width: int, height: int, grid_cols: int = 32) -> dict:
    """Fraction of the image area inside any board's bounding box, and the grid cells containing corners."""
    mask = np.zeros((height, width), bool)
    cells: set[int] = set()
    for r in recs:
        x0, y0, x1, y1 = (int(round(v)) for v in r["bbox"])
        mask[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1] = True
        cells |= corner_cells(r, width, height, grid_cols)
    rows = max(1, round(grid_cols * height / width))
    return {"area_frac": float(mask.mean()), "cells": len(cells), "cells_total": grid_cols * rows}
