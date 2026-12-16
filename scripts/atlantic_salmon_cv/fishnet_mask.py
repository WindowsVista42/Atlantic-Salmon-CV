"""Loss masks for the heatmap: where the network is told "no fish here", built from the annotated skeletons.

Idea: in a frame where some fish were not annotated, only the area around the annotated fish is supervised; everything else is ignored.
The area follows the fish: a capsule around the skeleton (the 6 keypoints joined head to tail) whose width tapers with a body profile
and scales with the fish's own length, so it turns with the fish and shrinks for far-away ones.

Everything here works on the network's output grid (input / stride). Keypoints are mm in the camera frame, K = [fx, fy, cx, cy] of the input.
"""

import numpy as np

# half body width at each keypoint as a fraction of the straight snout-to-tail-fork length (points 2-5 are the medians that `mask_tests.py widths` measures on the annotated data; the snout and tail fork are guesses)
HALF_WIDTH = np.array([0.04, 0.10, 0.12, 0.10, 0.055, 0.07])
MIN_RADIUS = 1.5               # cells: never thinner than this, so the cells around a far-away fish's heatmap peak stay supervised
TAIL_EXTRA = 0.04               # the mask continues this far (fraction of fork length) past the snout and the tail fork


def project(P, K):
    P = np.asarray(P, float)
    return np.stack([K[0] * P[..., 0] / P[..., 2] + K[2], K[1] * P[..., 1] / P[..., 2] + K[3]], -1)


def _grid(out_w, out_h):
    ys, xs = np.mgrid[0:out_h, 0:out_w]
    return xs + 0.5, ys + 0.5                                  # cell centres


def capsule(P, K, out_w, out_h, stride=4, half_width=HALF_WIDTH, grow=1.0, extra=TAIL_EXTRA):
    """Boolean (out_h, out_w): cells within the tapered capsule around one fish. The width in pixels is the body width in mm
    (fraction * fork length) seen at that keypoint's distance, so a fish pointing at the camera gets a short fat capsule and a far one a
    small one. `grow` scales all widths."""
    P = np.asarray(P, float)
    uv = project(P, K) / stride
    fork = np.linalg.norm(P[0] - P[-1])
    r = half_width * fork * K[0] / P[:, 2] / stride * grow           # pixel radius at each keypoint, in output cells
    pts, rad = list(uv), list(r)
    if extra > 0:                                                    # extend the ends along the first / last segment
        for end, nb in ((0, 1), (len(uv) - 1, len(uv) - 2)):
            d = uv[end] - uv[nb]
            n = np.linalg.norm(d)
            if n > 1e-6:
                ext = uv[end] + d / n * extra * fork * K[0] / P[end, 2] / stride
                if end == 0:
                    pts.insert(0, ext); rad.insert(0, r[0] * 0.6)
                else:
                    pts.append(ext); rad.append(r[-1] * 0.6)
    pts, rad = np.array(pts), np.maximum(np.array(rad), MIN_RADIUS)
    gx, gy = _grid(out_w, out_h)
    m = np.zeros((out_h, out_w), bool)
    for a, b, ra, rb in zip(pts[:-1], pts[1:], rad[:-1], rad[1:]):
        ab = b - a
        L2 = max(float(ab @ ab), 1e-9)
        t = np.clip(((gx - a[0]) * ab[0] + (gy - a[1]) * ab[1]) / L2, 0, 1)
        d = np.hypot(gx - (a[0] + t * ab[0]), gy - (a[1] + t * ab[1]))
        m |= d <= ra + t * (rb - ra)
    return m


def box(P, K, out_w, out_h, stride=4, margin=0.15):
    """Axis-aligned box around the keypoints, grown by `margin` of its size on every side (the baseline to beat)."""
    uv = project(np.asarray(P, float), K) / stride
    lo, hi = uv.min(0), uv.max(0)
    pad = (hi - lo) * margin
    pad = np.maximum(pad, 2.0)
    lo, hi = lo - pad, hi + pad
    gx, gy = _grid(out_w, out_h)
    return (gx >= lo[0]) & (gx <= hi[0]) & (gy >= lo[1]) & (gy <= hi[1])


def depth_gate(mask, depth_cells, P, K, stride=4, tol=150.0):
    """Drop cells of `mask` whose depth reading is clearly not on this fish: |depth - z of the nearest keypoint| > tol (mm). Cells with
    no reading stay (the sensor loses the fish as often as the background). depth_cells: (out_h, out_w) mm, NaN / 0 = no reading."""
    P = np.asarray(P, float)
    uv = project(P, K) / stride
    gx, gy = _grid(mask.shape[1], mask.shape[0])
    near = np.argmin((gx[..., None] - uv[:, 0]) ** 2 + (gy[..., None] - uv[:, 1]) ** 2, -1)
    zref = P[near, 2]
    d = np.asarray(depth_cells, float)
    ok = ~np.isfinite(d) | (d <= 0) | (np.abs(d - zref) <= tol)
    return mask & ok


def downsample_depth(depth_mm, stride=4):
    """Median of the valid readings in each stride x stride block -> (h / stride, w / stride); NaN where a block has none."""
    h, w = depth_mm.shape
    b = depth_mm[: h // stride * stride, : w // stride * stride].reshape(h // stride, stride, w // stride, stride).transpose(0, 2, 1, 3)
    b = b.reshape(h // stride, w // stride, -1).astype(float)
    b[~(np.isfinite(b) & (b > 0))] = np.nan
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmedian(b, -1)


def fish_mask(fish_P, K, out_w, out_h, stride=4, kind="taper", depth_cells=None, **kw):
    """Union over fish. kind: 'box', 'capsule' (constant width 0.1 of fork length), 'taper' (body profile), 'taper_depth' (taper + depth gate)."""
    m = np.zeros((out_h, out_w), bool)
    for P in fish_P:
        if kind == "box":
            f = box(P, K, out_w, out_h, stride, **kw)
        elif kind == "capsule":
            k2 = dict(kw)
            width = k2.pop("width", 0.10)
            f = capsule(P, K, out_w, out_h, stride, half_width=np.full(6, width), **k2)
        else:
            f = capsule(P, K, out_w, out_h, stride, **kw)
            if kind == "taper_depth" and depth_cells is not None:
                f = depth_gate(f, depth_cells, P, K, stride)
        m |= f
    return m


def loss_mask(fish_P, K, out_w, out_h, stride=4, depth_cells=None, cfg=None, hm=None):
    """Weights (out_h, out_w) float32 for the "no fish here" term of the heatmap loss. cfg: dict(kind, empty_weight, **fish_mask kwargs).
    A frame with annotated fish: 1 inside the mask around them, 0 everywhere else (nothing is known about the rest of the frame).
    `hm` (the frame's heatmap target) keeps the cells around every fish's peak (target > 0.1) supervised whatever the shape or depth gate
    says: the decode reads the offsets and depth there, and an occluder in front of the fish's centre must not switch them off.
    A frame with no fish at all (confirmed empty): `empty_weight` everywhere."""
    cfg = dict(cfg or {})
    empty_w = float(cfg.pop("empty_weight", 1.0))
    if not len(fish_P):
        return np.full((out_h, out_w), empty_w, np.float32)
    m = fish_mask(fish_P, K, out_w, out_h, stride, depth_cells=depth_cells, **cfg)
    if hm is not None:
        m = m | (np.asarray(hm).reshape(out_h, out_w) > 0.1)
    return m.astype(np.float32)
