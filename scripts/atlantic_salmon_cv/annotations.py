"""Labels written by the VR annotation tool: sessions of 3D fish skeletons, one JSON file per session.

    outputs/annotations/<session name>/labels.json
    {
      "meta":      {svo, calibration, depth_mode, width, height, fps, num_frames, K, baseline_mm, units},
      "keypoints": ["snout tip", "head / gill cover", "front body", "rear body", "caudal peduncle", "tail fork"],
      "sessions":  [{"start": unix time, "end": unix time | null}, ...],        # each time the session was opened / closed
      "frames":    {"1234": {"status": "labeled" | "empty", "fish": [{"kps": [[x, y, z] | null, ...6]}], "K": {...}, "t": ...}}
    }

Points are millimetres in the ZED left-camera frame of that recording (x right, y down, z forward), the same frame as the
point clouds the server sends; null means the keypoint was not visible. K is the rectified left intrinsics, so 2D training
targets are u = fx*x/z + cx, v = fy*y/z + cy. A frame that was never looked at has no record; "empty" means it was looked at
and has no usable fish (a real negative example). Each keypoint is inside the fish, at the centre of the cross-section
there (see docs/fish-keypoints.md).

A session belongs to one recording + calibration + depth mode (the 3D points depend on all three) and one keypoint list. The file is rewritten
atomically after every change, so a crash loses nothing.
"""

import json
import logging
import math
import os
import random
import re
import threading
import time
from pathlib import Path

from atlantic_salmon_cv.paths import OUTPUTS_DIR

log = logging.getLogger("xr")

KEYPOINTS = ["snout tip", "head / gill cover", "front body", "rear body", "caudal peduncle", "tail fork"]    # head to tail
ADJECTIVES = ["silver", "brisk", "quiet", "amber", "cold", "swift", "pale", "bright", "deep", "slate", "lucky", "keen",
              "mossy", "stormy", "salty", "northern", "restless", "gentle", "wild", "polished"]
FISH = ["salmon", "trout", "char", "grayling", "pike", "perch", "smelt", "herring", "minnow", "carp", "bass", "sturgeon",
        "whitefish", "sculpin", "dace", "roach", "shad", "bream"]
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,59}$")
SAME_KEYS = ("svo", "calibration", "depth_mode")           # a session can only be resumed with these unchanged


class SessionError(Exception):
    """A request the store refuses; `code` is the HTTP status to answer with."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _number(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SessionError(400, "keypoint coordinates must be finite numbers")
    return round(float(v), 1)


def clean_fish(fish_in) -> list[dict]:
    """Validate the fish of one PUT body: a list of {"kps": [len(KEYPOINTS) x ([x, y, z] | null)]}."""
    if not isinstance(fish_in, list):
        raise SessionError(400, "fish must be a list")
    out = []
    for f in fish_in:
        kps = f.get("kps") if isinstance(f, dict) else None
        if not isinstance(kps, list) or len(kps) != len(KEYPOINTS):
            raise SessionError(400, f"each fish needs exactly {len(KEYPOINTS)} keypoints (null when not visible)")
        row = []
        for p in kps:
            if p is None:
                row.append(None)
            elif isinstance(p, list) and len(p) == 3:
                row.append([_number(c) for c in p])
            else:
                raise SessionError(400, "a keypoint is null or [x, y, z]")
        out.append({"kps": row})
    return out


class AnnotationStore:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else OUTPUTS_DIR / "annotations"
        self._lock = threading.RLock()
        self.name: str | None = None
        self._doc: dict | None = None

    @property
    def active(self) -> bool:
        return self._doc is not None

    def _file(self, name: str) -> Path:
        return self.root / name / "labels.json"

    def list_sessions(self) -> list[str]:
        """Existing sessions, most recently changed first."""
        if not self.root.exists():
            return []
        found = [(p.stat().st_mtime, p.parent.name) for p in self.root.glob("*/labels.json")]
        return [n for _, n in sorted(found, reverse=True)]

    def _new_name(self) -> str:
        for _ in range(200):
            name = f"{random.choice(ADJECTIVES)}-{random.choice(FISH)}"
            if not self._file(name).exists():
                return name
        return f"session-{int(time.time())}"

    def _save_locked(self) -> None:
        path = self._file(self.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._doc, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)

    def start(self, meta: dict, name: str | None = None) -> dict:
        """Open a new session (generated name) or resume `name`. Returns the summary."""
        with self._lock:
            if self._doc is not None:
                raise SessionError(409, f"session {self.name} is already open")
            if name:
                if not NAME_RE.match(name):
                    raise SessionError(400, "session names use letters, digits, . _ - only")
                path = self._file(name)
                if path.exists():
                    try:
                        doc = json.loads(path.read_text(encoding="utf-8"))
                    except (OSError, ValueError) as e:
                        raise SessionError(500, f"could not read session {name}: {e}")
                    old = doc.get("meta", {})
                    for k in SAME_KEYS:
                        if old.get(k) != meta.get(k):
                            raise SessionError(409, f"session {name} was made with {k}={old.get(k)!r}, now it is {meta.get(k)!r}; "
                                                    "its 3D points would not match. Start a new session or restore the setting")
                    if doc.get("keypoints") != KEYPOINTS:
                        raise SessionError(409, f"session {name} was made with {len(doc.get('keypoints') or [])} keypoints, the tool now "
                                                f"uses {len(KEYPOINTS)}. Start a new session")
                    self._doc, self.name = doc, name
                    log.info("annotation: resumed session %s (%d frames labeled)", name, len(doc["frames"]))
                else:
                    self._doc, self.name = self._fresh(meta), name
            else:
                self.name = self._new_name()
                self._doc = self._fresh(meta)
            self._doc["sessions"].append({"start": time.time(), "end": None})
            self._save_locked()
            log.info("annotation: session %s open (%s)", self.name, self._file(self.name))
            return self.summary()

    @staticmethod
    def _fresh(meta: dict) -> dict:
        return {"meta": meta, "keypoints": KEYPOINTS, "sessions": [], "frames": {}}

    def end(self) -> dict:
        with self._lock:
            if self._doc is None:
                raise SessionError(409, "no session is open")
            self._doc["sessions"][-1]["end"] = time.time()
            self._save_locked()
            out = self.summary()
            log.info("annotation: session %s closed, %d frames labeled", self.name, len(out["labeled"]))
            self._doc, self.name = None, None
            return {**out, "active": False}

    def get(self, frame: int) -> dict | None:
        with self._lock:
            if self._doc is None:
                raise SessionError(409, "no session is open")
            return self._doc["frames"].get(str(frame))

    def put(self, frame: int, body: dict, K: dict) -> dict:
        """Store the labels of a frame. No fish and not "empty" removes the record (back to "never looked at")."""
        with self._lock:
            if self._doc is None:
                raise SessionError(409, "no session is open")
            if not isinstance(body, dict):
                raise SessionError(400, "body must be a JSON object")
            fish = clean_fish(body.get("fish", []))
            if fish:
                rec = {"status": "labeled", "fish": fish}
            elif body.get("status") == "empty":
                rec = {"status": "empty", "fish": []}
            else:
                rec = None
            if rec is None:
                self._doc["frames"].pop(str(frame), None)
            else:
                rec.update(K=K, t=round(time.time(), 3))
                self._doc["frames"][str(frame)] = rec
            self._save_locked()
            log.info("annotation: frame %d -> %s", frame, f"{len(fish)} fish" if fish else (rec["status"] if rec else "cleared"))
            return self.summary()

    def summary(self) -> dict:
        with self._lock:
            out = {"active": self._doc is not None, "name": self.name, "keypoints": KEYPOINTS, "labeled": []}
            if self._doc is not None:
                out["labeled"] = sorted([int(k), len(v["fish"])] for k, v in self._doc["frames"].items())
                out["path"] = str(self._file(self.name))
            return out
