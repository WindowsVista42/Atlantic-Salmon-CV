"""Augmentations for FishNet training clips (1..T consecutive RGB-D frames, newest first) with the 3D labels kept consistent.

    rgbs, depths, K2, fish2, info = augment_clip(rgbs, depths, K, fish, rng, cfg=AugCfg(), stride=4)

rgbs  list of (H, W, 3) uint8 BGR, depths list of (H, W) float32 mm (0 / NaN / inf = hole), K = [fx, fy, cx, cy] for that
size, fish = list of (nk, 3) mm arrays. Returned depths use 0 for holes. Everything is a pure function of the arguments and rng.

Three groups, each switchable (`AugCfg.enabled(geometry=, photometric=, depth=)`):

geometry     one random map for the whole clip, mirrored exactly in K and the 3D labels (checks in tests/test_fishnet_aug.py):
             horizontal flip, zoom + shift (a virtual change of focal length: z unchanged), roll about the optical axis
             (the labels rotate about z), and a depth scale (scene scaled about the camera: image unchanged, every z and the
             fish size scale together, which teaches the net to read the depth channel instead of memorising fish size).
photometric  RGB only: exposure / contrast / gamma / saturation / hue / per-channel gain, underwater colour cast, depth-dependent
             haze (backscatter), uneven lighting (gradient, vignette, lamp spot, slow patches), caustics, defocus and motion
             blur, sensor noise, exposure flicker between frames.
depth        depth values and validity only: per-pixel white noise, patchy smooth noise (multi-octave value noise, applied only
             inside thresholded patches), thresholded smooth-noise holes, speckle holes, block / stripe holes, and particles
             (marine snow: small blobs that are holes or false near depth, drawn as bright specks in RGB too and drifting
             between frames). Noise is partly shared and partly independent between the frames of a clip, as in a real
             temporally unstable depth map.

The "smooth noise" is fractal value noise (random grids at several scales, bicubically upsampled and summed). It plays the
role simplex noise would, without a dependency. Labels never change under photometric / depth augmentation.
"""

from dataclasses import dataclass, replace

import cv2
import numpy as np


# ---- camera helpers -----------------------------------------------------------------------------------------------------
def project(P, K):
    """P: (..., 3) mm camera frame -> (..., 2) pixels. K = [fx, fy, cx, cy]."""
    fx, fy, cx, cy = K
    return np.stack([fx * P[..., 0] / P[..., 2] + cx, fy * P[..., 1] / P[..., 2] + cy], -1)


def backproject(uv, z, K):
    fx, fy, cx, cy = K
    return np.stack([(uv[..., 0] - cx) * z / fx, (uv[..., 1] - cy) * z / fy, z], -1)


# ---- configuration ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class AugCfg:
    # geometry
    flip: float = 0.5                      # probability of a horizontal flip
    zoom: tuple = (0.8, 1.25)              # log-uniform
    shift: float = 0.2                     # max translation, fraction of the image size
    p_roll: float = 0.6
    roll_deg: float = 15.0                 # uniform in +-roll_deg
    p_depth_scale: float = 0.5
    depth_scale: float = 0.15              # log-uniform in +-this (0.15 -> 0.86x .. 1.16x)
    # photometric
    p_photo: float = 1.0                   # gate for the whole group
    exposure_stops: float = 0.7
    contrast: tuple = (0.75, 1.3)
    gamma: tuple = (0.7, 1.4)
    saturation: tuple = (0.55, 1.3)
    hue_deg: float = 8.0
    gain_sigma: float = 0.07               # per-channel log gain
    p_cast: float = 0.5                    # underwater colour cast (red absorbed first, green / blue tint)
    p_haze: float = 0.5
    haze_beta: tuple = (0.1, 1.0)          # attenuation per metre
    p_light: float = 0.6                   # uneven lighting: gradient, vignette, lamp spot, slow patches
    light_strength: float = 0.35
    p_caustics: float = 0.25
    caustic_strength: tuple = (0.1, 0.35)
    p_blur: float = 0.3
    blur_sigma: tuple = (0.4, 1.8)
    p_motion_blur: float = 0.15
    motion_len: tuple = (3, 9)
    noise_sigma: float = 0.025             # sensor noise, max std of a clip (fraction of full scale)
    flicker: float = 0.03                  # std of the exposure change between frames of a clip (stops)
    # depth
    p_depth: float = 1.0                   # gate for the whole group
    p_white: float = 0.8
    white_rel: tuple = (0.002, 0.02)       # per-pixel relative noise std, log-uniform
    p_patch: float = 0.6                   # smooth noise on thresholded patches
    patch_cover: tuple = (0.1, 0.6)
    patch_rel: tuple = (0.01, 0.06)
    p_hole_patch: float = 0.6              # thresholded smooth noise -> invalid
    hole_cover: tuple = (0.003, 0.12)      # log-uniform
    p_speckle: float = 0.5
    speckle_frac: tuple = (0.001, 0.03)
    p_particles: float = 0.6
    particle_count: tuple = (3, 80)
    particle_radius: tuple = (1.0, 5.0)    # px at network input size
    particle_drift: float = 5.0            # max px / frame
    p_blocks: float = 0.4                  # rectangular + stripe holes (stereo failures)
    p_depth_off: float = 0.02              # whole depth channel dropped: the net must fall back to RGB
    temporal_rho: tuple = (0.0, 0.8)       # share of the depth noise common to all frames of a clip

    def enabled(self, geometry=True, photometric=True, depth=True) -> "AugCfg":
        """Copy with the named groups turned off."""
        c = self
        if not geometry:
            c = replace(c, flip=0.0, zoom=(1.0, 1.0), shift=0.0, p_roll=0.0, p_depth_scale=0.0)
        if not photometric:
            c = replace(c, p_photo=0.0)
        if not depth:
            c = replace(c, p_depth=0.0)
        return c


# ---- noise --------------------------------------------------------------------------------------------------------------
def fbm(rng, h, w, cells=(3, 6, 12), persistence=0.55) -> np.ndarray:
    """Fractal value noise (h, w) float32, zero mean, unit std. `cells` = grid cells along the width at each octave."""
    out = np.zeros((h, w), np.float32)
    amp = 1.0
    for c in cells:
        gw = max(2, int(c))
        gh = max(2, int(round(c * h / w)))
        out += amp * cv2.resize(rng.standard_normal((gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        amp *= persistence
    out -= out.mean()
    return out / (out.std() + 1e-6)


def fbm_series(rng, n, h, w, rho, cells=(3, 6, 12)) -> list[np.ndarray]:
    """n noise fields with unit variance; a fraction `rho` of the variance is common to all of them (temporal correlation)."""
    shared = fbm(rng, h, w, cells)
    return [np.sqrt(rho) * shared + np.sqrt(1 - rho) * fbm(rng, h, w, cells) for _ in range(n)]


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _loguniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


# ---- geometry -----------------------------------------------------------------------------------------------------------
def _draw_geometry(rng, cfg, K, fish, W, H, stride):
    """Random (flip, theta, scale, shift) that keeps every fish centre in view and in its own output cell; identity if none found."""
    c0 = np.array([(W - 1) / 2, (H - 1) / 2])
    can_roll = abs(K[0] - K[1]) < 1e-4 * K[0]            # rolling needs square pixels (rectified images have them)
    uv0 = [project(np.asarray(P), K) for P in fish]
    for _ in range(10):
        sx = -1.0 if rng.random() < cfg.flip else 1.0
        th = np.deg2rad(rng.uniform(-cfg.roll_deg, cfg.roll_deg)) if (can_roll and rng.random() < cfg.p_roll) else 0.0
        s = _loguniform(rng, *cfg.zoom) if cfg.zoom[0] != cfg.zoom[1] else 1.0
        t = rng.uniform(-cfg.shift, cfg.shift, 2) * (W, H) if cfg.shift else np.zeros(2)
        Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.diag([sx, 1.0])
        ok, cells = True, set()
        for uv in uv0:
            c = s * Q @ (uv.mean(0) - c0) + c0 + t
            cell = (int(c[0] // stride), int(c[1] // stride))
            ok &= bool(0 <= c[0] < W and 0 <= c[1] < H and cell not in cells)
            cells.add(cell)
        if ok:
            return Q, s, t, c0
    return np.eye(2), 1.0, np.zeros(2), c0


def geometry(rng, cfg, rgbs, depths, K, fish, stride):
    """-> rgbs, depths, K', fish', M (2x3 map of old pixels -> new pixels), info."""
    H, W = rgbs[0].shape[:2]
    K = np.asarray(K, np.float64)
    fish = [np.asarray(P, np.float64) for P in fish]
    ds = 1.0
    if rng.random() < cfg.p_depth_scale:                 # scene scaled about the camera: same image, every z and the fish size scale
        ds = _loguniform(rng, 1 / (1 + cfg.depth_scale), 1 + cfg.depth_scale)
        fish = [P * ds for P in fish]
        depths = [d * ds for d in depths]
    Q, s, t, c0 = _draw_geometry(rng, cfg, K, fish, W, H, stride)
    A = s * Q
    b = c0 - A @ c0 + t
    M = np.concatenate([A, b[:, None]], 1)
    K2 = np.array([s * K[0], s * K[1], *(A @ K[2:] + b)])
    fish2 = [np.concatenate([P[:, :2] @ Q.T, P[:, 2:]], 1) for P in fish]
    if not np.allclose(M, [[1, 0, 0], [0, 1, 0]]):
        rgbs = [cv2.warpAffine(r, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114)) for r in rgbs]
        depths = [cv2.warpAffine(d, M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) for d in depths]
    flipped = np.linalg.det(Q) < 0                        # Q = R(theta) diag(+-1, 1)
    roll = float(np.rad2deg(np.arctan2(Q[1, 0] * (-1 if flipped else 1), Q[1, 1])))
    return rgbs, depths, K2, fish2, M, dict(flip=bool(flipped), zoom=s, roll_deg=roll, depth_scale=ds)


# ---- photometric --------------------------------------------------------------------------------------------------------
_YIQ = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])


def _color_matrix(rng, cfg):
    """3x3 RGB colour matrix: hue rotation, saturation, per-channel gain, optional underwater cast."""
    h = np.deg2rad(rng.uniform(-cfg.hue_deg, cfg.hue_deg))
    sat = rng.uniform(*cfg.saturation)
    rot = np.array([[1, 0, 0], [0, np.cos(h), -np.sin(h)], [0, np.sin(h), np.cos(h)]])
    M = np.linalg.inv(_YIQ) @ np.diag([1, sat, sat]) @ rot @ _YIQ
    gain = np.exp(rng.normal(0, cfg.gain_sigma, 3))
    if rng.random() < cfg.p_cast:                        # red absorbed first; random green vs blue water
        gain *= np.array([rng.uniform(0.5, 1.0), rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)])
    return np.diag(gain) @ M


def _light_field(rng, H, W, strength):
    """Multiplicative lighting (H, W): top-to-bottom gradient, vignette, optional lamp spot, slow patches."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / W - 0.5, yy / H - 0.5
    ang = rng.uniform(0, 2 * np.pi) if rng.random() < 0.3 else np.pi / 2                 # mostly light from above
    L = 1 + strength * rng.uniform(-1, 1) * (np.cos(ang) * u + np.sin(ang) * v) * 2
    L = L - rng.uniform(0, strength) * (u ** 2 + v ** 2) * 3                             # vignette
    if rng.random() < 0.4:
        cx, cy, sg = rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(0.15, 0.45)
        L = L + strength * rng.uniform(0.3, 1.2) * np.exp(-((u - cx) ** 2 + (v - cy) ** 2) / (2 * sg ** 2))
    L = L + strength * 0.5 * fbm(rng, H, W, (2, 4))
    return np.clip(L, 0.3, 2.2).astype(np.float32)


def photometric(rng, cfg, rgbs, depths):
    """RGB only. rgbs: list of uint8 BGR (newest first); depths: clean depth (mm, 0 = hole) used for the haze. -> list of uint8 BGR."""
    T, (H, W) = len(rgbs), rgbs[0].shape[:2]
    C = _color_matrix(rng, cfg)
    gamma = _loguniform(rng, *cfg.gamma)
    contrast = rng.uniform(*cfg.contrast)
    stops = rng.uniform(-cfg.exposure_stops, cfg.exposure_stops)
    L = _light_field(rng, H, W, cfg.light_strength) if rng.random() < cfg.p_light else None
    haze = None
    if rng.random() < cfg.p_haze:
        veil = rng.uniform(0.05, 0.5) * np.array([rng.uniform(0.2, 0.6), rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0)])   # bluish-green veiling light (RGB)
        haze = (rng.uniform(*cfg.haze_beta), veil.astype(np.float32))
    caustic = None
    if rng.random() < cfg.p_caustics:
        caustic = (rng.uniform(*cfg.caustic_strength), fbm_series(rng, T, H, W, rho=rng.uniform(0.5, 0.9), cells=(5, 10, 20)))
    blur_sigma = rng.uniform(*cfg.blur_sigma) if rng.random() < cfg.p_blur else 0.0
    motion = rng.random() < cfg.p_motion_blur
    mang, mlen = rng.uniform(0, np.pi), rng.uniform(*cfg.motion_len)
    out = []
    for t in range(T):
        x = cv2.cvtColor(rgbs[t], cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        x = x ** gamma
        x = (x - 0.5) * contrast + 0.5
        x = x * np.float32(2.0 ** (stops + rng.normal(0, cfg.flicker)))
        x = x @ C.T.astype(np.float32)
        if haze is not None:
            d = depths[t].astype(np.float32)
            ok = d > 0
            zf = np.where(ok, d, np.median(d[ok]) if ok.any() else 1000.0) / 1000.0
            tr = np.exp(-haze[0] * cv2.GaussianBlur(zf, (0, 0), 3))[..., None]
            x = x * tr + haze[1] * (1 - tr)
        if L is not None:
            x = x * L[..., None]
        if caustic is not None:
            n = caustic[1][t]
            ridge = np.exp(-(n / 0.35) ** 2)             # thin bright lines where the noise crosses zero
            ridge = cv2.GaussianBlur(ridge, (0, 0), 1.2)
            x = x * (1 + caustic[0] * (ridge - ridge.mean()) / (ridge.std() + 1e-6) * 0.6)[..., None]
        if blur_sigma > 0:
            x = cv2.GaussianBlur(x, (0, 0), blur_sigma)
        if motion:
            n = max(3, int(round(mlen * rng.uniform(0.7, 1.3))))
            k = np.zeros((n, n), np.float32)
            c = (n - 1) / 2
            dx, dy = np.cos(mang) * c, np.sin(mang) * c
            cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
            x = cv2.filter2D(x, -1, k / max(k.sum(), 1))
        out.append(x)
    return out                                           # float RGB, still unclipped; finished by `finish_rgb`


def finish_rgb(rng, noise_max, xs, specks=None):
    """Specks (bright particles), sensor noise (std drawn up to `noise_max`), quantise: list of float RGB -> list of uint8 BGR."""
    out = []
    nsig = rng.uniform(0, noise_max)
    for t, x in enumerate(xs):
        if specks is not None:
            a = specks[t]
            x = x * (1 - a[..., None]) + a[..., None] * np.array([0.9, 0.95, 1.0], np.float32)
        if nsig > 0:
            x = x + rng.standard_normal(x.shape, dtype=np.float32) * nsig * (0.4 + np.clip(x, 0, 1))
        out.append(cv2.cvtColor((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
    return out


# ---- depth --------------------------------------------------------------------------------------------------------------
def _particles(rng, cfg, T, H, W):
    """Marine-snow particles drifting between frames. Per frame t (0 = newest): list of (x, y, r, near_depth_m or None, alpha)."""
    n = int(rng.integers(cfg.particle_count[0], cfg.particle_count[1] + 1))
    pos = rng.uniform((0, 0), (W, H), (n, 2))
    vel = rng.normal(0, cfg.particle_drift / 2, (n, 2))
    rad = np.exp(rng.uniform(np.log(cfg.particle_radius[0]), np.log(cfg.particle_radius[1]), n))
    kind = rng.random(n)                                  # < 0.6: hole, otherwise a false near surface
    near = rng.uniform(0.25, 1.5, n)
    alpha = rng.uniform(0.15, 0.9, n)
    return [[(*(pos[i] - vel[i] * t), rad[i], None if kind[i] < 0.6 else near[i], alpha[i]) for i in range(n)] for t in range(T)]


def depth_corrupt(rng, cfg, depths, particles=None):
    """Depth maps (mm, 0 = hole) -> corrupted copies. `particles` as from _particles (or None)."""
    T, (H, W) = len(depths), depths[0].shape
    rho = rng.uniform(*cfg.temporal_rho)
    out = [d.astype(np.float32).copy() for d in depths]
    if rng.random() < cfg.p_white:
        sig = _loguniform(rng, *cfg.white_rel)
        for d in out:
            d *= 1 + sig * rng.standard_normal((H, W), dtype=np.float32)
    if rng.random() < cfg.p_patch:
        amp, cover = rng.uniform(*cfg.patch_rel), rng.uniform(*cfg.patch_cover)
        fields, gate = fbm_series(rng, T, H, W, rho), fbm_series(rng, T, H, W, rho, cells=(2, 4))
        for d, f, g in zip(out, fields, gate):
            thr = np.quantile(g, 1 - cover)
            d *= 1 + amp * f * smoothstep((g - thr) / 0.4 + 0.5)          # smooth noise only inside the thresholded patches
    if rng.random() < cfg.p_hole_patch:
        cover = _loguniform(rng, *cfg.hole_cover)
        for d, f in zip(out, fbm_series(rng, T, H, W, rho, cells=(6, 12, 24, 48))):
            d[f > np.quantile(f, 1 - cover)] = 0
    if rng.random() < cfg.p_speckle:
        frac = _loguniform(rng, *cfg.speckle_frac)
        grow = rng.random() < 0.5
        for d in out:
            m = rng.random((H, W)) < frac
            if grow:
                m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            d[m] = 0
    if rng.random() < cfg.p_blocks:
        for d in out:
            for _ in range(rng.integers(0, 4)):
                w, h = rng.integers(10, 120, 2)
                x0, y0 = rng.integers(0, W - w), rng.integers(0, H - h)
                d[y0:y0 + h, x0:x0 + w] = 0
            for _ in range(rng.integers(0, 3)):
                th = rng.integers(2, 12)
                if rng.random() < 0.5:
                    y0 = rng.integers(0, H - th); d[y0:y0 + th, :] = 0
                else:
                    x0 = rng.integers(0, W - th); d[:, x0:x0 + th] = 0
    specks = None
    if particles is not None:
        specks = []
        for d, plist in zip(out, particles):
            hole, near, a = np.zeros((H, W), np.uint8), np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
            for x, y, r, z, al in plist:
                c = (int(round(x)), int(round(y)))
                if z is None:
                    cv2.circle(hole, c, max(1, int(round(r))), 1, -1)
                else:
                    cv2.circle(near, c, max(1, int(round(r))), z * 1000.0, -1)
                cv2.circle(a, c, max(1, int(round(r))), al, -1)
            d[hole > 0] = 0
            nm = near > 0
            d[nm] = np.where((d[nm] > 0) & (d[nm] < near[nm]), d[nm], near[nm])      # a particle in front of the surface (or in a hole)
            specks.append(cv2.GaussianBlur(a, (0, 0), 0.7))
    cleaned = []
    for d in out:
        d = np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float32)
        cleaned.append(d)
    return cleaned, specks


# ---- everything ---------------------------------------------------------------------------------------------------------
def augment_clip(rgbs, depths, K, fish, rng, cfg: AugCfg = AugCfg(), stride=4):
    """See the module docstring. -> rgbs (uint8 BGR), depths (float32 mm, 0 = hole), K', fish', info."""
    depths = [np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float32) for d in depths]
    rgbs, depths, K2, fish2, M, info = geometry(rng, cfg, rgbs, depths, K, fish, stride)
    info["M"] = M
    T, (H, W) = len(rgbs), rgbs[0].shape[:2]
    use_depth = rng.random() < cfg.p_depth
    particles = _particles(rng, cfg, T, H, W) if (use_depth and rng.random() < cfg.p_particles) else None
    photo = rng.random() < cfg.p_photo
    xs = photometric(rng, cfg, rgbs, depths) if photo else None
    if use_depth:
        depths, specks = depth_corrupt(rng, cfg, depths, particles)
        if rng.random() < cfg.p_depth_off:
            depths = [np.zeros_like(d) for d in depths]
    else:
        specks = None
    if photo or specks is not None:
        if xs is None:
            xs = [cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 for r in rgbs]
        rgbs = finish_rgb(rng, cfg.noise_sigma if photo else 0.0, xs, specks)
    info.update(particles=particles is not None)
    return rgbs, depths, K2, fish2, info
