"""
Shared utilities: image IO, depth -> height map, letterboxing, Dataset, model, keypoint decoding.

Manifest columns (see prepare_manifest.py):
  image_id, fish_id, dataset, rgb_path, depth_path (blank for RGB-only), mask_path,
  snout_x, snout_y, fork_x, fork_y, weight_g, length_cm,
  thickness_cm, height_cm (only for depth fish; may be blank),
  cm_per_px (filled by prepare_manifest.py if blank), split ('dev'/'test'), fold (0-4 / -1)
"""
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMG_SIZE = 512            # letterboxed network input (square)
# Depth units. None = auto-detect per image: if the median valid depth is < 20 the values are assumed to be
# metres (x1000 -> mm), otherwise millimetres. Set to 1.0 or 1000.0 explicitly once you have checked
# (python inspect_npy.py ... prints the depth range). Wrong units silently break the height map.
DEPTH_TO_MM = None
# Colour order of .npy RGB images (stereo cameras often store BGR). jpg/png are always read via OpenCV -> RGB.
NPY_IS_BGR = False
DEPTH_NORM_CM = 10.0      # height-above-belt (cm) is divided by this for the network
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------- IO
def resolve(root, p):
    p = Path(str(p))
    return p if p.is_absolute() else Path(root) / p


def depth_scale_of(r):
    """Per-row multiplier for height-above-belt (manifest column depth_scale, default 1.0). Used when a rig's depth
    maps are systematically scaled (e.g. stereo computed with the wrong focal length/baseline for that resolution)."""
    s = r.get("depth_scale", 1.0) if isinstance(r, dict) else getattr(r, "depth_scale", 1.0)
    try:
        s = float(s)
    except (TypeError, ValueError):
        return 1.0
    return s if np.isfinite(s) and s > 0 else 1.0


def has_depth(row):
    v = row.get("depth_path", None)
    return isinstance(v, str) and len(v.strip()) > 0


def read_rgb(path):
    """HxWx3 uint8 RGB from a jpg/png or from a .npy array (HxWx3 or HxWx4, uint8 or float)."""
    if str(path).endswith(".npy"):
        a = np.load(str(path))
        if a.ndim == 2:
            a = np.repeat(a[..., None], 3, axis=2)
        a = a[..., :3]                                   # drop alpha (e.g. BGRA from a ZED camera)
        if a.dtype != np.uint8:
            a = a.astype(np.float32)
            a = a * 255.0 if a.max() <= 1.0 + 1e-6 else a
            a = np.clip(a, 0, 255).astype(np.uint8)
        if NPY_IS_BGR:
            a = a[..., ::-1]
        return np.ascontiguousarray(a)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def image_size(path):
    """(width, height) without decoding pixels: header for jpg/png, memory-map for .npy."""
    if str(path).endswith(".npy"):
        sh = np.load(str(path), mmap_mode="r").shape
        return int(sh[1]), int(sh[0])
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def read_mask(path):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0).astype(np.uint8)


def read_depth_mm(path, shape_hw=None):
    p = str(path)
    d = np.load(p) if p.endswith(".npy") else cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(path)
    d = np.squeeze(d).astype(np.float32)
    d[~np.isfinite(d)] = 0
    if DEPTH_TO_MM is not None:
        d = d * DEPTH_TO_MM
    else:
        pos = d[d > 0]
        d = d * (1000.0 if pos.size and np.median(pos) < 20 else 1.0)
    if shape_hw is not None and d.shape[:2] != tuple(shape_hw):
        d = cv2.resize(d, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
    return d


def height_map_cm(depth_mm, tol_mm=15.0, n_iter=5, stride=4, seed_band_mm=40.0):
    """
    Height above the belt/table plane, in cm (>= 0), from a top-down depth image.
    Mask-free on purpose, so it can be computed identically at inference time.
    The belt is the DOMINANT depth layer: seed on the histogram mode (10 mm bins), fit a plane to pixels within
    +-seed_band of that mode, then refit on the pixels that lie within +-tol of the plane. Fish sit closer to the camera
    and drop out of the fit; far background (floor, walls) is ignored. (An earlier version anchored on the 'farther half'
    of the pixels, which locks onto the room floor and gives a 16 cm 'height' for the belt itself.)
    Invalid depth (<= 0) gets height 0.
    """
    valid = depth_mm > 0
    if valid.sum() < 1000:
        return np.zeros_like(depth_mm, dtype=np.float32)
    H, W = depth_mm.shape
    yy, xx = np.mgrid[0:H:stride, 0:W:stride]
    d_s = depth_mm[0:H:stride, 0:W:stride]
    v_s = valid[0:H:stride, 0:W:stride]
    xs, ys, ds = xx[v_s].astype(np.float64), yy[v_s].astype(np.float64), d_s[v_s].astype(np.float64)
    lo, hi = np.percentile(ds, 1), np.percentile(ds, 99)
    hi = max(hi, lo + 30.0)                        # guard: constant / near-constant depth maps
    hist, edges = np.histogram(ds, bins=np.arange(lo, hi + 10.0, 10.0))
    hist = np.convolve(hist, np.ones(3) / 3.0, mode="same")
    mode = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])
    inl = np.abs(ds - mode) < seed_band_mm
    coef = None
    for it in range(n_iter):
        if inl.sum() < 200:
            break
        A_ = np.c_[xs[inl], ys[inl], np.ones(inl.sum())]
        coef, *_ = np.linalg.lstsq(A_, ds[inl], rcond=None)
        resid = ds - (coef[0] * xs + coef[1] * ys + coef[2])
        inl = np.abs(resid) < (tol_mm if it >= 1 else 2 * tol_mm)
    if coef is None:
        return np.zeros_like(depth_mm, dtype=np.float32)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    plane = coef[0] * X + coef[1] * Y + coef[2]
    h = np.clip(plane - depth_mm, 0, None) / 10.0   # mm -> cm
    h[~valid] = 0.0
    return h.astype(np.float32)


# ----------------------------------------------------------------- letterboxing
def letterbox(arr, size, interp):
    h, w = arr.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    r = cv2.resize(arr, (nw, nh), interpolation=interp)
    pady, padx = (size - nh) // 2, (size - nw) // 2
    out = np.zeros((size, size) + arr.shape[2:], arr.dtype)
    out[pady:pady + nh, padx:padx + nw] = r
    return out, dict(sx=nw / w, sy=nh / h, padx=padx, pady=pady, nw=nw, nh=nh, w=w, h=h)


def kps_to_letterbox(kps, m):
    k = np.asarray(kps, np.float32).copy()
    k[:, 0] = (k[:, 0] + 0.5) * m["sx"] - 0.5 + m["padx"]
    k[:, 1] = (k[:, 1] + 0.5) * m["sy"] - 0.5 + m["pady"]
    return k


def kps_to_original(kps, m):
    k = np.asarray(kps, np.float32).copy()
    k[:, 0] = (k[:, 0] - m["padx"] + 0.5) / m["sx"] - 0.5
    k[:, 1] = (k[:, 1] - m["pady"] + 0.5) / m["sy"] - 0.5
    return k


def prob_to_original_mask(prob, m, thr=0.5):
    """(size,size) probability map -> binary mask at original resolution."""
    crop = prob[m["pady"]:m["pady"] + m["nh"], m["padx"]:m["padx"] + m["nw"]]
    full = cv2.resize(crop, (m["w"], m["h"]), interpolation=cv2.INTER_LINEAR)
    return (full > thr).astype(np.uint8)


# ---------------------------------------------------------------------- dataset
def make_heatmaps(kps, size, sigma):
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    return np.stack([np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma ** 2)) for x, y in kps]).astype(np.float32)


def build_aug():
    # Flips are safe: keypoints are labelled by identity (snout / fork), not left / right.
    # Scale is capped at 1.05 so that fish stay inside the frame. Photometric ops touch RGB only.
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Affine(rotate=(-20, 20), translate_percent=(-0.04, 0.04), scale=(0.85, 1.05),
                     border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.7),
            A.RandomBrightnessContrast(0.25, 0.25, p=0.5),
            A.HueSaturationValue(8, 15, 15, p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.GaussNoise(p=0.2),
        ],
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        additional_targets={"height": "mask"},
    )


class FishDataset(Dataset):
    def __init__(self, df, root, use_depth=False, train=False, size=IMG_SIZE):
        self.df = df.reset_index(drop=True)
        self.root, self.use_depth, self.train, self.size = root, use_depth, train, size
        self.sigma = 6.0 * size / 512.0
        self.aug = build_aug() if train else None
        if use_depth:
            missing = [r.image_id for r in self.df.itertuples() if not has_depth(r._asdict())]
            assert not missing, f"use_depth=True but these rows have no depth_path: {missing[:5]}..."

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        rgb = read_rgb(resolve(self.root, r.rgb_path))
        mask = read_mask(resolve(self.root, r.mask_path))
        if mask.shape != rgb.shape[:2]:     # keypoints live in RGB pixel space; keep the mask aligned to them
            mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        kps = np.array([[r.snout_x, r.snout_y], [r.fork_x, r.fork_y]], np.float32)

        rgb_l, m = letterbox(rgb, self.size, cv2.INTER_AREA)
        mask_l, _ = letterbox(mask, self.size, cv2.INTER_NEAREST)
        kps_l = kps_to_letterbox(kps, m)
        h_l = None
        if self.use_depth:
            hp = r.get("height_path", "")
            if isinstance(hp, str) and hp:                      # precomputed by cache_dataset.py (much faster)
                hm = np.load(resolve(self.root, hp)).astype(np.float32)
                if hm.shape != rgb.shape[:2]:
                    hm = cv2.resize(hm, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            else:
                d = read_depth_mm(resolve(self.root, r.depth_path), rgb.shape[:2])
                hm = height_map_cm(d) * depth_scale_of(r)
            h_l, _ = letterbox(hm, self.size, cv2.INTER_LINEAR)

        if self.train:
            for _ in range(8):  # retry until both keypoints stay inside the frame
                kw = dict(image=rgb_l, mask=mask_l, keypoints=kps_l)
                if h_l is not None:
                    kw["height"] = h_l
                out = self.aug(**kw)
                k = np.array(out["keypoints"], np.float32)
                if np.all((k >= 0) & (k < self.size)):
                    rgb_l, mask_l, kps_l = out["image"], out["mask"], k
                    if h_l is not None:
                        h_l = out["height"]
                    break

        x = (rgb_l.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = x.transpose(2, 0, 1)
        if h_l is not None:
            x = np.concatenate([x, (h_l[None] / DEPTH_NORM_CM).astype(np.float32)], 0)
        hm = make_heatmaps(kps_l, self.size, self.sigma)
        return {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "mask": torch.from_numpy(mask_l[None].astype(np.float32)),
            "hm": torch.from_numpy(hm),
            "kps_orig": torch.from_numpy(kps),
            "meta": np.array([m["sx"], m["sy"], m["padx"], m["pady"], m["w"], m["h"], m["nw"], m["nh"]], np.float32),
            "idx": i,
        }


# ------------------------------------------------------------------------ model
def build_model(use_depth=False, encoder="resnet34", pretrained=True):
    import segmentation_models_pytorch as smp
    # 3 output channels: [mask logit, snout heatmap logit, fork heatmap logit]
    model = smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None,
                     in_channels=4 if use_depth else 3, classes=3)
    # start heatmap outputs near 0 (sigmoid(-4) ~ 0.02) instead of 0.5 -> far more stable early training
    with torch.no_grad():
        model.segmentation_head[0].bias[1:] = -4.0
    return model


def meta_to_dict(v):
    v = [float(a) for a in v]
    return dict(sx=v[0], sy=v[1], padx=int(v[2]), pady=int(v[3]), w=int(v[4]), h=int(v[5]), nw=int(v[6]), nh=int(v[7]))


def decode_keypoints(heat, win=3):
    """heat: (K,H,W) numpy probabilities -> (K,2) sub-pixel (x,y) via local centroid around the argmax."""
    K, H, W = heat.shape
    out = np.zeros((K, 2), np.float32)
    for k in range(K):
        y, x = np.unravel_index(np.argmax(heat[k]), (H, W))
        y0, y1, x0, x1 = max(0, y - win), min(H, y + win + 1), max(0, x - win), min(W, x + win + 1)
        p = heat[k, y0:y1, x0:x1]
        ys, xs = np.mgrid[y0:y1, x0:x1]
        s = p.sum() + 1e-8
        out[k] = ((p * xs).sum() / s, (p * ys).sum() / s)
    return out


def largest_component(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    k = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (lab == k).astype(np.uint8)


def load_manifest(path):
    df = pd.read_csv(path)
    for c in ["depth_path", "thickness_cm", "height_cm"]:
        if c not in df.columns:
            df[c] = np.nan if c != "depth_path" else ""
    df["depth_path"] = df["depth_path"].fillna("").astype(str)
    return df
