"""Working files for the fish annotator (scripts/fish_annotator.py): one JSON file per recording that holds every frame you
imported from the VR tool or decided on, plus the cached model scan and the list of frames to review.

    outputs/annotator/<source key>.json        the working file: the labels training reads
    outputs/annotator/<source key>.scan.json   the model's predictions on every n-th frame (a cache, safe to delete)

The source key is recording + calibration + depth mode, the same key `fishnet_data` uses, because the 3D points depend on all three.

Working file
    {"version": 1, "keypoints": [...6 names], "meta": {svo, calibration, depth_mode, width, height, fps, num_frames, K},
     "imported": [VR session names], "frames": {"1234": {"state", "origin", "fish": [{"kps": [[x, y, z] * 6], "score": s}], "reason", "t"}}}

    state   unreviewed   not looked at yet (a VR label waiting for confirmation); never used for training
            confirmed    you checked the fish (and fixed them if needed); used for training
            empty        you checked there is no fish; used for training as a negative
            needs_vr     a bad read or a fish the model missed; kept out of training until it is fixed in VR
    origin  vr (imported), model (a prediction), probe (a frame with no prediction, shown for a yes / no check)

Training reads only confirmed and empty frames (`training_frames`). Frames that are only in the list because the scan found a
fish or because they are probes have no record until you decide on them.
"""

import bisect
import json
import time
from pathlib import Path

import numpy as np

from atlantic_salmon_cv.paths import OUTPUTS_DIR

REVIEW_DIR = OUTPUTS_DIR / "annotator"
KEYPOINTS = ["snout tip", "head / gill cover", "front body", "rear body", "caudal peduncle", "tail fork"]
STATES = ("unreviewed", "confirmed", "empty", "needs_vr")
STORE_THR = 0.1                      # the scan stores detections down to this score; the list uses the (higher) display threshold
VERSION = 1


def source_key(svo, calibration, depth_mode) -> str:
    """File-system safe id of a recording + calibration + depth mode (matches fishnet_data.Source.key)."""
    import re
    safe = lambda s: re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")
    return safe(f"{Path(svo).stem}__{Path(calibration).stem if calibration else 'factory'}__{depth_mode}")


def _write(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc), encoding="utf-8")
    tmp.replace(path)


# ---- deduplication -------------------------------------------------------------------------------------------------------
def dedup(dets, dist_mm: float = 100.0):
    """dets: [(P (6, 3) mm, score)]. Skeletons whose mean keypoint distance to a better-scoring one is under `dist_mm` are dropped.
    -> kept list, best first."""
    kept = []
    for P, s in sorted(dets, key=lambda d: -d[1]):
        P = np.asarray(P, np.float64)
        if all(np.linalg.norm(P - Q, axis=1).mean() >= dist_mm for Q, _ in kept):
            kept.append((P, float(s)))
    return kept


# ---- the working file ----------------------------------------------------------------------------------------------------
class ReviewFile:
    def __init__(self, path: Path, doc: dict):
        self.path, self.doc = Path(path), doc
        self.frames: dict[int, dict] = {int(k): v for k, v in doc["frames"].items()}

    @classmethod
    def create(cls, svo, calibration, depth_mode, meta: dict, root: Path | None = None):
        """New (or existing) working file for a recording. `meta`: width, height, fps, num_frames, K {fx, fy, cx, cy}."""
        path = Path(root or REVIEW_DIR) / f"{source_key(svo, calibration, depth_mode)}.json"
        if path.exists():
            return cls(path, json.loads(path.read_text(encoding="utf-8")))
        m = dict(svo=str(svo), calibration=str(calibration) if calibration else None, depth_mode=depth_mode, **meta)
        return cls(path, dict(version=VERSION, keypoints=KEYPOINTS, meta=m, imported=[], frames={}))

    @property
    def meta(self) -> dict:
        return self.doc["meta"]

    def save(self) -> None:
        self.doc["frames"] = {str(k): v for k, v in sorted(self.frames.items())}
        _write(self.path, self.doc)

    def get(self, idx: int) -> dict | None:
        return self.frames.get(int(idx))

    def state(self, idx: int) -> str:
        r = self.frames.get(int(idx))
        return r["state"] if r else "unreviewed"

    def set(self, idx: int, rec: dict | None) -> None:
        """Replace the record of a frame (None removes it, which is what undoing a decision on a list-only frame does)."""
        if rec is None:
            self.frames.pop(int(idx), None)
        else:
            self.frames[int(idx)] = rec

    def import_vr(self, root: Path | None = None, log=print) -> dict:
        """Add the labels of every VR session of this recording + calibration + depth mode (later edits of a frame win among
        sessions). Frames already in the working file are never overwritten. -> counts."""
        from atlantic_salmon_cv.annotations import KEYPOINTS as VR_KEYPOINTS
        root = Path(root or OUTPUTS_DIR / "annotations")
        P = lambda x: Path(x) if x else None                              # compare paths as paths (separators, case)
        want = (P(self.meta["svo"]), P(self.meta.get("calibration")), self.meta["depth_mode"])
        found: dict[int, tuple[float, dict]] = {}
        names, partial = [], 0
        for p in sorted(root.glob("*/labels.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            m = d.get("meta", {})
            if d.get("keypoints") != list(VR_KEYPOINTS) or (P(m.get("svo")), P(m.get("calibration")), m.get("depth_mode")) != want:
                continue
            names.append(p.parent.name)
            for k, rec in d["frames"].items():
                if rec.get("status") not in ("labeled", "empty") or (int(k) in found and rec.get("t", 0) < found[int(k)][0]):
                    continue
                found[int(k)] = (rec.get("t", 0), rec)
        n_new = n_skip = 0
        for k, (t, rec) in found.items():
            if k in self.frames:
                n_skip += 1
                continue
            fish = []
            for f in rec["fish"]:
                if all(q is not None for q in f["kps"]):
                    fish.append(dict(kps=[list(map(float, q)) for q in f["kps"]]))
                else:
                    partial += 1
            if rec["status"] == "labeled" and not fish:
                continue                                              # only incomplete fish: nothing to confirm
            self.frames[k] = dict(state="unreviewed", origin="vr", fish=fish, reason=None, t=t)
            n_new += 1
        self.doc["imported"] = sorted(set(self.doc.get("imported", [])) | set(names))
        counts = dict(sessions=names, new=n_new, already_there=n_skip, incomplete_fish_left_out=partial)
        log(f"imported {n_new} frames from {len(names)} VR session(s) ({partial} fish with a missing keypoint left out)")
        return counts

    def counts(self) -> dict:
        c = {s: 0 for s in STATES}
        for r in self.frames.values():
            c[r["state"]] += 1
        return c

    def needs_vr(self) -> list[dict]:
        return [dict(frame=i, reason=r.get("reason"), origin=r.get("origin")) for i, r in sorted(self.frames.items()) if r["state"] == "needs_vr"]

    def export_needs_vr(self, path: Path) -> int:
        rows = self.needs_vr()
        _write(Path(path), dict(svo=self.meta["svo"], depth_mode=self.meta["depth_mode"], fps=self.meta.get("fps"), frames=rows))
        return len(rows)


def training_frames(path: Path) -> tuple[dict, dict]:
    """Working file -> ({frame: [(6, 3) arrays]} for confirmed and empty frames (empty = []), its meta)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for k, r in doc["frames"].items():
        if r["state"] == "confirmed" and r["fish"]:
            out[int(k)] = [np.array(f["kps"], np.float64) for f in r["fish"]]
        elif r["state"] == "empty" or (r["state"] == "confirmed" and not r["fish"]):
            out[int(k)] = []
    return out, doc["meta"]


# ---- the model scan ------------------------------------------------------------------------------------------------------
class ScanCache:
    """The model's predictions on every `stride`-th frame: frame -> (best heatmap score, [(P (6, 3) mm, score)]) with scores >= STORE_THR."""

    def __init__(self, path: Path, weights_id: str, stride: int):
        self.path, self.weights_id, self.stride = Path(path), weights_id, int(stride)
        self.frames: dict[int, tuple[float, list]] = {}
        self.dirty = 0
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                if d.get("weights_id") == weights_id and d.get("stride") == self.stride:
                    self.frames = {int(k): (v[0], [(np.array(p, np.float64).reshape(-1, 3), s) for s, p in v[1]]) for k, v in d["frames"].items()}
            except (OSError, ValueError):
                pass

    def add(self, idx: int, best: float, dets) -> None:
        self.frames[int(idx)] = (float(best), [(np.asarray(P, np.float64), float(s)) for P, s in dets if s >= STORE_THR])
        self.dirty += 1

    def save(self) -> None:
        doc = dict(weights_id=self.weights_id, stride=self.stride,
                   frames={str(k): [round(b, 4), [[round(s, 4), np.round(P, 1).ravel().tolist()] for P, s in dets]] for k, (b, dets) in sorted(self.frames.items())})
        _write(self.path, doc)
        self.dirty = 0

    def todo(self, total: int) -> list[int]:
        return [i for i in range(0, total, self.stride) if i not in self.frames]


def weights_id(path) -> str:
    p = Path(path)
    st = p.stat()
    return f"{p.name}:{st.st_size}:{int(st.st_mtime)}"


# ---- the list of frames to review ----------------------------------------------------------------------------------------
def detections(scan: dict, idx: int, thr: float, dedup_mm: float):
    """Display detections of a scanned frame: those at or above `thr`, with overlapping skeletons collapsed."""
    if idx not in scan:
        return []
    return dedup([(P, s) for P, s in scan[idx][1] if s >= thr], dedup_mm)


def build_list(frames: dict, scan: dict, total: int, *, thr: float = 0.3, dedup_mm: float = 100.0, spacing: int = 30, near: int = 15,
               probe_every: int = 30) -> list[tuple[int, str]]:
    """The frames to go through, in time order, as (frame, kind) with kind vr / model / probe.

    - every frame in the working file (imported VR labels and anything you decided on),
    - scanned frames with a fish at or above `thr`, at least `spacing` frames apart and `near` frames from a frame already listed
      (so the model's frames after your VR labels come about a second later, for as long as the fish is predicted),
    - one probe per `probe_every` frames in stretches with nothing listed nearby: the scanned frame with the highest score,
      which is the one the model is least sure is empty. Probes only appear where the scan has reached.
    """
    items = {i: r.get("origin", "vr") for i, r in frames.items()}
    taken = sorted(items)
    last = -10 ** 9
    for idx in sorted(scan):
        if idx - last < spacing or not detections(scan, idx, thr, dedup_mm):
            continue
        j = bisect.bisect_left(taken, idx)
        if any(abs(taken[k] - idx) < near for k in (j - 1, j) if 0 <= k < len(taken)):
            continue
        items[idx] = "model"
        bisect.insort(taken, idx)
        last = idx
    by_window: dict[int, list[int]] = {}
    for idx in scan:
        by_window.setdefault(idx // probe_every, []).append(idx)
    for w, idxs in sorted(by_window.items()):
        free = [i for i in idxs if not any(abs(taken[k] - i) < near for k in (bisect.bisect_left(taken, i) - 1, bisect.bisect_left(taken, i)) if 0 <= k < len(taken))]
        if free:
            items[max(free, key=lambda i: scan[i][0])] = "probe"          # probes do not keep each other away, only the frames already listed
    return sorted(items.items())


def next_index(states: list[str], pos: int, step: int, unreviewed_only: bool) -> int | None:
    """Position of the next (step=+1) or previous (step=-1) list entry, optionally only unreviewed ones; None if there is none."""
    i = pos + step
    while 0 <= i < len(states):
        if not unreviewed_only or states[i] == "unreviewed":
            return i
        i += step
    return None


def new_record(state: str, origin: str, fish, reason: str | None = None) -> dict:
    return dict(state=state, origin=origin, fish=[dict(kps=np.round(np.asarray(P), 1).tolist(), **({"score": round(float(s), 3)} if s is not None else {}))
                                                  for P, s in fish], reason=reason, t=time.time())
