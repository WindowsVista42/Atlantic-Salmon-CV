"""FishNet training data: annotation sessions -> sources -> frame cache -> clips of 1..T frames with 6-keypoint targets.

Source     one recording + calibration + depth mode (what the 3D labels depend on). Sessions made with the same three are merged
           (later edits of a frame win). Several recordings = several sources; `discover_sources` finds them all.
Cache      data/fishnet_cache_v2/<source key>/<frame>.npz holds the frame at network input size (RGB as PNG, depth as uint16 mm
           PNG, K scaled). About 0.4 MB a frame. `build_cache` decodes only what is missing (the ZED SDK + GPU are needed
           for that, and only for that); labelled frames AND their previous frames (temporal models) are cached.
Clips      `FishClips` yields (5 * frames, H, W) network inputs, newest frame first, plus targets, with augmentation
           (fishnet_aug) applied to the whole clip. It lives in a module, not the notebook, so DataLoader workers can run on Windows.
Split      `split_samples` holds out whole blocks of consecutive frames per recording (never a random frame next to a training
           frame) or whole recordings.
"""

import json
import re
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from atlantic_salmon_cv.fish_model import IMAGENET_MEAN, IMAGENET_STD, KEYPOINTS, clip_tensor
from atlantic_salmon_cv.fishnet_aug import AugCfg, augment_clip, project
from atlantic_salmon_cv import fishnet_gpu_aug as gpu_aug
from atlantic_salmon_cv.fishnet_mask import downsample_depth, loss_mask
from atlantic_salmon_cv.paths import DATA_DIR, OUTPUTS_DIR
from atlantic_salmon_cv.review_store import REVIEW_DIR, source_key, training_frames

CACHE_ROOT = DATA_DIR / "fishnet_cache_v2"
ANNOTATIONS = OUTPUTS_DIR / "annotations"
NK = len(KEYPOINTS)


# ---- sources ------------------------------------------------------------------------------------------------------------
@dataclass
class Source:
    key: str                                   # file-system safe id: <recording>__<calibration>__<depth mode>
    svo: Path
    calibration: Path | None
    depth_mode: str
    K: dict                                    # full-size rectified left intrinsics {fx, fy, cx, cy}
    size: tuple                                # (width, height) of the recording
    fps: float
    frames: dict                               # frame -> list of (NK, 3) mm arrays; [] = looked at, no fish ("empty")
    sessions: list = field(default_factory=list)
    partial_fish: int = 0                      # fish left out because a keypoint was null
    num_frames: int | None = None              # length of the recording when the labels recorded it

    @property
    def recording(self) -> str:
        return self.svo.stem

    @property
    def labeled(self) -> list[int]:
        return sorted(i for i, f in self.frames.items() if f)

    @property
    def empty(self) -> list[int]:
        return sorted(i for i, f in self.frames.items() if not f)

    def K_list(self) -> list[float]:
        return [self.K[k] for k in ("fx", "fy", "cx", "cy")]


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def discover_sources(root: Path | None = None, include=None, exclude=(), min_labeled: int = 1, log=print, review_root: Path | None = None) -> list[Source]:
    """Every annotation session under `root` (default outputs/annotations) with the current keypoint list, grouped into sources.
    include: session names to use (None = all); exclude: session names to skip; sources with fewer than `min_labeled` labelled
    frames are dropped. Fish with a null keypoint are not used (counted in Source.partial_fish).

    A recording that has a working file from the annotator (outputs/annotator/<key>.json, `review_root`) uses that file instead of its VR
    sessions: only the frames you confirmed (and the ones you marked empty) are training data, so unconfirmed VR labels, frames
    marked "needs VR" and frames not yet reviewed are all left out."""
    review_root = Path(review_root) if review_root is not None else (Path(root).parent / "annotator" if root is not None else REVIEW_DIR)
    root = Path(root or ANNOTATIONS)
    groups: dict[tuple, dict] = {}
    for path in sorted(root.glob("*/labels.json")):
        name = path.parent.name
        if (include is not None and name not in include) or name in exclude:
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            log(f"skip {name}: unreadable ({e})")
            continue
        if doc.get("keypoints") != list(KEYPOINTS):
            log(f"skip {name}: {len(doc.get('keypoints') or [])} keypoints, expected {NK}")
            continue
        m = doc["meta"]
        if not Path(m["svo"]).is_file():
            log(f"skip {name}: recording not found: {m['svo']}")
            continue
        g = groups.setdefault((m["svo"], m.get("calibration"), m["depth_mode"]), dict(meta=m, frames={}, sessions=[], partial=0))
        g["sessions"].append(name)
        for k, rec in doc["frames"].items():
            old = g["frames"].get(int(k))
            if old is None or rec.get("t", 0) >= old.get("t", 0):
                g["frames"][int(k)] = rec
    out = []
    for (svo, calib, mode), g in groups.items():
        m, frames, partial = g["meta"], {}, 0
        for k, rec in g["frames"].items():
            fish = [np.array(f["kps"], np.float64) for f in rec["fish"] if all(p is not None for p in f["kps"])]
            partial += len(rec["fish"]) - len(fish)
            if rec["status"] == "labeled" and not fish:
                continue                                    # only partial fish: neither a positive nor a clean negative
            frames[k] = fish if rec["status"] == "labeled" else []
        src = Source(key=_safe(f"{Path(svo).stem}__{Path(calib).stem if calib else 'factory'}__{mode}"), svo=Path(svo),
                     calibration=Path(calib) if calib else None, depth_mode=mode, K=m["K"], size=(m["width"], m["height"]),
                     fps=float(m.get("fps", 30)), frames=frames, sessions=g["sessions"], partial_fish=partial, num_frames=m.get("num_frames"))
        rp = review_root / f"{src.key}.json"
        if rp.is_file():
            src.frames, _ = training_frames(rp)
            src.sessions, src.partial_fish = src.sessions + ["review"], 0
        if len(src.labeled) >= min_labeled:
            out.append(src)
        else:
            log(f"skip {src.key}: {len(src.labeled)} labelled frames")
    have = {s.key for s in out} | {source_key(svo, calib, mode) for svo, calib, mode in groups}
    for rp in sorted(review_root.glob("*.json")) if review_root.is_dir() else []:          # working files of recordings without a VR session
        if rp.name.endswith((".scan.json", ".needs_vr.json")) or rp.stem in have:        # side files of the annotator, not working files
            continue
        frames, m = training_frames(rp)
        if not Path(m["svo"]).is_file():
            log(f"skip {rp.stem}: recording not found: {m['svo']}")
            continue
        src = Source(key=rp.stem, svo=Path(m["svo"]), calibration=Path(m["calibration"]) if m.get("calibration") else None, depth_mode=m["depth_mode"],
                     K=m["K"], size=(m["width"], m["height"]), fps=float(m.get("fps", 30)), frames=frames, sessions=["review"], num_frames=m.get("num_frames"))
        if len(src.labeled) >= min_labeled:
            out.append(src)
        else:
            log(f"skip {src.key}: {len(src.labeled)} labelled frames")
    return sorted(out, key=lambda s: s.key)


def summary_rows(sources: list[Source]) -> list[dict]:
    rows = []
    for s in sources:
        fish = [P for i in s.labeled for P in s.frames[i]]
        z = np.array([P[:, 2] for P in fish]) if fish else np.zeros((0, NK))
        fk = [np.linalg.norm(P[0] - P[-1]) / 10 for P in fish]
        rows.append(dict(source=s.key, sessions=",".join(s.sessions), labeled=len(s.labeled), empty=len(s.empty), fish=len(fish),
                         multi=sum(len(s.frames[i]) > 1 for i in s.labeled), partial=s.partial_fish,
                         z_mm=(float(z.min()), float(np.median(z)), float(z.max())) if len(z) else None,
                         fork_cm=(float(np.mean(fk)), float(np.std(fk))) if fk else None))
    return rows


# ---- cache --------------------------------------------------------------------------------------------------------------
def input_size(size, scale=0.5, stride=4) -> tuple[int, int]:
    w, h = round(size[0] * scale), round(size[1] * scale)
    if w % stride or h % stride:
        raise ValueError(f"network input {w}x{h} must be a multiple of the output stride {stride}")
    return w, h


def cache_dir(src: Source, root: Path | None = None) -> Path:
    return Path(root or CACHE_ROOT) / src.key


def frame_file(src: Source, idx: int, root: Path | None = None) -> Path:
    return cache_dir(src, root) / f"{idx:06d}.npz"


def write_cache_entry(path: Path, rgb_small: np.ndarray, depth_small_mm: np.ndarray, Ks: np.ndarray) -> None:
    """Atomic write of one cached frame: network-size BGR uint8 + depth in mm (NaN / inf / <= 0 = hole) + scaled K."""
    d = np.asarray(depth_small_mm, np.float32)
    d16 = np.where(np.isfinite(d) & (d > 0) & (d < 65535), np.round(d), 0).astype(np.uint16)
    png = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    tmp = path.with_name(path.stem + ".tmp.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(tmp, rgb=cv2.imencode(".png", rgb_small, png)[1], depth=cv2.imencode(".png", d16, png)[1], K=np.asarray(Ks, np.float64))
    tmp.replace(path)


def read_cache_entry(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (rgb BGR uint8, depth float32 mm with 0 = hole, scaled K [fx, fy, cx, cy])."""
    with np.load(path) as z:
        rgb = cv2.imdecode(z["rgb"], cv2.IMREAD_COLOR)
        depth = cv2.imdecode(z["depth"], cv2.IMREAD_UNCHANGED).astype(np.float32)
        return rgb, depth, z["K"]


def cache_ok(path: Path) -> bool:
    try:
        read_cache_entry(path)
        return True
    except Exception:
        return False


def wanted_frames(src: Source, idxs, frames: int = 3, gap: int = 1) -> list[int]:
    """The frames to cache for training on `idxs`: each one plus its `frames - 1` predecessors `gap` apart (not below 0)."""
    need = {max(0, i - gap * k) for i in idxs for k in range(frames)}
    return sorted(need)


def build_cache(src: Source, idxs, scale=0.5, stride=4, root: Path | None = None, log=print) -> dict:
    """Decode the missing frames of `idxs` from the recording into the cache (ZED SDK + GPU depth). Resumable: existing, readable
    files are kept; frames the SDK reports corrupted get a `.bad` marker and are not retried. Returns counts."""
    from atlantic_salmon_cv.zed_io import CorruptedFrame, SvoReader        # needs pyzed; imported late so the rest works without it
    in_w, in_h = input_size(src.size, scale, stride)
    todo = []
    for i in sorted(set(idxs)):
        p = frame_file(src, i, root)
        if p.with_suffix(".bad").exists() or (p.exists() and cache_ok(p)):
            continue
        p.unlink(missing_ok=True)
        todo.append(i)
    stats = dict(new=0, bad=0, kept=len(set(idxs)) - len(todo))
    if not todo:
        return stats
    reader = SvoReader(src.svo, calibration_file=src.calibration, depth_mode=src.depth_mode)
    try:
        rk = reader.calibration()["rectified"]["left"]
        for k in ("fx", "fy", "cx", "cy"):
            if abs(rk[k] - src.K[k]) > 1e-3:
                raise RuntimeError(f"{src.key}: the reader's {k} {rk[k]} differs from the labels' {src.K[k]}; the calibration or depth mode changed")
        Ks = np.array(src.K_list()) * (in_w / reader.width)
        t0 = time.time()
        for n, i in enumerate(todo, 1):
            p = frame_file(src, i, root)
            try:
                rgb, _ = reader.read(i)
                depth = reader.read_depth(i)
            except CorruptedFrame:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.with_suffix(".bad").write_text("corrupted in the recording")
                stats["bad"] += 1
                continue
            write_cache_entry(p, cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA),
                              cv2.resize(depth, (in_w, in_h), interpolation=cv2.INTER_NEAREST), Ks)        # nearest: never blend across holes
            stats["new"] += 1
            if n % 100 == 0:
                log(f"  {src.key}: {n}/{len(todo)} frames, {(time.time() - t0) / n:.2f} s/frame")
    finally:
        reader.close()
    return stats


# ---- samples and splits -------------------------------------------------------------------------------------------------
def make_samples(sources: list[Source], root: Path | None = None) -> list[tuple[int, int]]:
    """(source index, frame) for every labelled / empty frame whose own cache file exists."""
    return [(si, i) for si, s in enumerate(sources) for i in sorted(s.frames) if frame_file(s, i, root).exists()]


def split_samples(sources, samples, val_frac=0.2, block=300, seed=0, val_recordings=()):
    """-> (train, val). Per recording, frames are grouped in blocks of `block` consecutive frame numbers and whole blocks go to
    the held-out set until it holds ~`val_frac` of that recording's samples; sources of one recording share the assignment.
    Recordings named in `val_recordings` (svo file stem) are held out completely. A recording with a single block stays in train."""
    by_rec: dict[str, dict[int, int]] = {}
    for si, i in samples:
        r = sources[si].recording
        by_rec.setdefault(r, {}).setdefault(i // block, 0)
        by_rec[r][i // block] += 1
    val_blocks: dict[str, set] = {}
    for rec, blocks in by_rec.items():
        if rec in val_recordings:
            val_blocks[rec] = set(blocks)
            continue
        total, got, chosen = sum(blocks.values()), 0, set()
        order = sorted(blocks, key=lambda b: np.random.default_rng([seed, zlib.crc32(rec.encode()), b]).random())
        for b in order:
            if len(blocks) - len(chosen) <= 1 or got >= val_frac * total:
                break
            chosen.add(b); got += blocks[b]
        val_blocks[rec] = chosen
    tr, va = [], []
    for si, i in samples:
        (va if (i // block) in val_blocks[sources[si].recording] else tr).append((si, i))
    return tr, va


# ---- targets ------------------------------------------------------------------------------------------------------------
def gauss_sigma(extent_cells: float) -> float:
    return max(1.0, 0.06 * extent_cells)


def make_targets(fish_P, Ks, out_w, out_h, stride=4, maxf=8):
    """fish_P: list of (nk, 3) mm arrays; Ks = [fx, fy, cx, cy] of the network input. -> heatmap (1, h, w) and per-fish arrays.
    Fish whose centre cell is already taken, and fish beyond `maxf`, are skipped (rare)."""
    nk = len(fish_P[0]) if fish_P else NK
    hm = np.zeros((1, out_h, out_w), np.float32)
    ys, xs = np.mgrid[0:out_h, 0:out_w]
    t = dict(ctr=np.zeros((maxf, 2), np.int64), off=np.zeros((maxf, nk, 2), np.float32), logz=np.zeros((maxf, nk), np.float32),
             P=np.zeros((maxf, nk, 3), np.float32), valid=np.zeros(maxf, np.float32), sig=np.zeros(maxf, np.float32))
    used, n = set(), 0
    for P in fish_P:
        if n >= maxf:
            break
        P = np.asarray(P, np.float64)
        uv = project(P, Ks) / stride
        c = uv.mean(0)
        cx, cy = int(np.clip(np.floor(c[0]), 0, out_w - 1)), int(np.clip(np.floor(c[1]), 0, out_h - 1))
        if (cx, cy) in used:
            continue
        used.add((cx, cy))
        sg = gauss_sigma(np.linalg.norm(uv[0] - uv[-1]))
        hm[0] = np.maximum(hm[0], np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sg ** 2)))
        t["ctr"][n] = (cy, cx); t["off"][n] = uv - np.array([cx, cy]); t["logz"][n] = np.log(P[:, 2])
        t["P"][n] = P; t["valid"][n] = 1; t["sig"][n] = sg
        n += 1
    return hm, t


# ---- dataset ------------------------------------------------------------------------------------------------------------
class FishClips(Dataset):
    """One item per (source, frame): a clip of `frames` frames (newest first, `gap` apart; missing / corrupted previous frames repeat
    the next newer one), augmented as a unit, as a (5 * frames, H, W) input with targets.

    data: dict(frames, gap, in_w, in_h, stride, maxf, mean, std). Optional data["loss_mask"] = dict(kind, empty_weight, ...) (fishnet_mask.loss_mask)
    adds a `lm` map: where the heatmap loss may say "no fish here" (around the annotated fish only; see fishnet_mask). Without it nothing
    changes. aug: AugCfg or None. fixed_seed: draw the augmentation of item i
    from (fixed_seed, i), so evaluation under augmentation is repeatable; None = fresh randomness on every access."""

    def __init__(self, sources, samples, data: dict, aug: AugCfg | None = None, root: Path | None = None, fixed_seed: int | None = None,
                 gpu_photo: bool = False):
        self.sources, self.samples, self.data, self.aug, self.root, self.fixed_seed = sources, list(samples), data, aug, root, fixed_seed
        self.gpu_photo = bool(gpu_photo and aug is not None and data["frames"] == 1)

    def __len__(self):
        return len(self.samples)

    def load_clip(self, si: int, idx: int):
        d, src = self.data, self.sources[si]
        rgbs, depths, K = [], [], None
        for k in range(d["frames"]):
            p = frame_file(src, max(0, idx - d["gap"] * k), self.root)
            try:
                if p.with_suffix(".bad").exists():
                    raise FileNotFoundError
                r, dp, K = read_cache_entry(p)
            except Exception:
                if not rgbs:
                    raise
                r, dp = rgbs[-1], depths[-1]
            rgbs.append(r); depths.append(dp)
        return rgbs, depths, K

    def finish_batch(self, b: dict) -> dict:
        """With gpu_photo the loader delivers compact items (uint8 / int16 images + augmentation parameters); this builds `x` from them
        on the GPU (call it on a batch already on the device). Other batches pass through unchanged."""
        if "rgb" not in b:
            return b
        d = self.data
        b = dict(b)
        b["x"] = gpu_aug.compose(b, d.get("mean", IMAGENET_MEAN), d.get("std", IMAGENET_STD))
        for k in [k for k in b if k in ("rgb", "depth", "dclean", "alpha") or k.startswith("ph_")]:
            del b[k]
        return b

    def __getitem__(self, i):
        si, idx = self.samples[i]
        d = self.data
        rgbs, depths, Ks = self.load_clip(si, idx)
        fish = [np.asarray(P, np.float64) for P in self.sources[si].frames.get(idx, [])]     # unlabelled frames (jitter clips): no fish
        compact = None
        if self.aug is not None:
            rng = np.random.default_rng() if self.fixed_seed is None else np.random.default_rng([self.fixed_seed, i])
            if self.gpu_photo:
                compact = gpu_aug.augment_clip_compact(rgbs, depths, Ks, fish, rng, self.aug, d["stride"])
                depths, Ks, fish = [compact["depth"]], compact["K"], compact["fish"]
            else:
                rgbs, depths, Ks, fish, _ = augment_clip(rgbs, depths, Ks, fish, rng, self.aug, d["stride"])
        hm, t = make_targets(fish, Ks, d["in_w"] // d["stride"], d["in_h"] // d["stride"], d["stride"], d["maxf"])
        out = dict(hm=torch.from_numpy(hm), K=torch.tensor(Ks, dtype=torch.float32), idx=idx, src=si)
        if compact is not None:
            out.update(gpu_aug.to_item(compact))
        else:
            out["x"] = clip_tensor(rgbs, depths, d.get("mean", IMAGENET_MEAN), d.get("std", IMAGENET_STD))
        out.update({k: torch.from_numpy(v) for k, v in t.items()})
        if d.get("loss_mask"):
            used = [t["P"][n].astype(np.float64) for n in range(len(t["valid"])) if t["valid"][n]]      # the fish that really are in the targets
            dc = downsample_depth(np.asarray(depths[0], np.float32), d["stride"]) if used else None
            out["lm"] = torch.from_numpy(loss_mask(used, Ks, hm.shape[-1], hm.shape[-2], d["stride"], dc, d["loss_mask"], hm))[None]
        return out
