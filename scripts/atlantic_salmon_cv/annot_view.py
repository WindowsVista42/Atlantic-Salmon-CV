"""The drawing and dragging maths of the fish annotator, kept out of the window code so it can be tested without a display.

RGB view      a crop of the frame (or all of it) mapped to a panel: screen = (pixel - (x0, y0)) * s
Top-down view the cloud seen from above, x to the right and z (distance from the camera) up: screen = (W/2 + (X - Xc) k, H/2 - (Z - Zc) k)
Keypoints are millimetres in the ZED left-camera frame (x right, y down, z forward); K = [fx, fy, cx, cy] of the full-size frame.
"""

import cv2
import numpy as np

BG = (18, 18, 22)
STATE_RGB = {"unreviewed": (95, 95, 108), "confirmed": (80, 200, 120), "empty": (90, 150, 230), "needs_vr": (240, 160, 60)}
KP_RGB = [(255, 64, 64), (255, 160, 48), (255, 238, 64), (64, 224, 96), (64, 160, 255), (192, 96, 255)]       # head to tail, as in the VR tool


def project(P, K):
    P = np.asarray(P, float)
    return np.stack([K[0] * P[..., 0] / P[..., 2] + K[2], K[1] * P[..., 1] / P[..., 2] + K[3]], -1)


# ---- RGB view -----------------------------------------------------------------------------------------------------------------
def rgb_view(fish_uv, frame_w, frame_h, pw, ph, zoom: bool, mul: float = 1.0):
    """-> (x0, y0, s): the panel shows image pixels x0.. at scale s. `fish_uv` (n, 2): the selected fish's keypoints in pixels."""
    if zoom and fish_uv is not None and len(fish_uv):
        lo, hi = fish_uv.min(0), fish_uv.max(0)
        vw = max((hi[0] - lo[0]) * 1.6, (hi[1] - lo[1]) * 1.6 * pw / ph, 360.0) / mul
        c = (lo + hi) / 2
        vh = vw * ph / pw
        x0, y0 = c[0] - vw / 2, c[1] - vh / 2
        if vw <= frame_w:                                   # slide the window back over the image when it would hang off an edge
            x0 = float(np.clip(x0, 0, frame_w - vw))
        if vh <= frame_h:
            y0 = float(np.clip(y0, 0, frame_h - vh))
        return x0, y0, pw / vw
    vw = frame_w / mul
    return (frame_w - vw) / 2, (frame_h - vw * ph / pw) / 2, pw / vw


def rgb_panel(rgb_bgr, view, pw, ph):
    x0, y0, s = view
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float64)
    out = cv2.warpAffine(rgb_bgr, M, (pw, ph), flags=cv2.INTER_LINEAR if s < 1.5 else cv2.INTER_CUBIC, borderValue=BG[::-1])
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def to_screen_rgb(uv, view):
    x0, y0, s = view
    return (np.asarray(uv, float) - [x0, y0]) * s


def from_screen_rgb(xy, view):
    x0, y0, s = view
    return np.asarray(xy, float) / s + [x0, y0]


# ---- top-down view ------------------------------------------------------------------------------------------------------------
def topdown_view(fish_P, pw, ph, zoom: bool, mul: float = 1.0, band: float = 150.0):
    """-> dict(Xc, Zc, k, y0, y1): window centred on the selected fish (x, z), points kept within `band` mm of its height range."""
    if zoom and fish_P is not None and len(fish_P):
        P = np.asarray(fish_P, float)
        half = max(max(np.ptp(P[:, 0]), np.ptp(P[:, 2])) * 0.5 * 1.6, 160.0) / mul
        return dict(Xc=float(P[:, 0].mean()), Zc=float(P[:, 2].mean()), k=pw / (2 * half), y0=float(P[:, 1].min() - band), y1=float(P[:, 1].max() + band))
    return dict(Xc=0.0, Zc=1200.0, k=pw / (2 * 1800.0 / mul), y0=-1e9, y1=1e9)


def to_screen_td(P, win, pw, ph):
    P = np.asarray(P, float)
    return np.stack([pw / 2 + (P[..., 0] - win["Xc"]) * win["k"], ph / 2 - (P[..., 2] - win["Zc"]) * win["k"]], -1)


def from_screen_td(xy, win, pw, ph):
    """-> (X, Z) in mm."""
    return (xy[0] - pw / 2) / win["k"] + win["Xc"], (ph / 2 - xy[1]) / win["k"] + win["Zc"]


def build_cloud(rgb_bgr, depth_mm, K, stride=2, zmin=250.0, zmax=4000.0):
    """Every `stride`-th pixel with valid depth -> (N, 3) float32 mm points, (N, 3) uint8 RGB colours."""
    z = depth_mm[::stride, ::stride]
    v, u = np.mgrid[0:depth_mm.shape[0]:stride, 0:depth_mm.shape[1]:stride]
    ok = np.isfinite(z) & (z > zmin) & (z < zmax)
    zz = z[ok].astype(np.float64)
    pts = np.stack([(u[ok] - K[2]) * zz / K[0], (v[ok] - K[3]) * zz / K[1], zz], -1).astype(np.float32)
    return pts, np.ascontiguousarray(rgb_bgr[::stride, ::stride][ok][:, ::-1])


def render_topdown(pts, cols, win, pw, ph, psize=2):
    """Cloud seen from above (the highest point of each column wins) with a 100 mm grid. -> (ph, pw, 3) uint8 RGB."""
    img = np.empty((ph, pw, 3), np.uint8)
    img[:] = BG
    half_w, half_h = pw / 2 / win["k"], ph / 2 / win["k"]
    for g in np.arange(np.ceil((win["Xc"] - half_w) / 100) * 100, win["Xc"] + half_w, 100.0):
        x = int(round(pw / 2 + (g - win["Xc"]) * win["k"])); img[:, x:x + 1] = (32, 32, 38) if g % 500 else (52, 52, 60)
    for g in np.arange(np.ceil((win["Zc"] - half_h) / 100) * 100, win["Zc"] + half_h, 100.0):
        y = int(round(ph / 2 - (g - win["Zc"]) * win["k"])); img[y:y + 1, :] = (32, 32, 38) if g % 500 else (52, 52, 60)
    if len(pts):
        m = (np.abs(pts[:, 0] - win["Xc"]) < half_w * 1.05) & (np.abs(pts[:, 2] - win["Zc"]) < half_h * 1.05) & (pts[:, 1] >= win["y0"]) & (pts[:, 1] <= win["y1"])
        p, c = pts[m], cols[m]
        if len(p):
            sx = np.round(pw / 2 + (p[:, 0] - win["Xc"]) * win["k"]).astype(np.int64)
            sy = np.round(ph / 2 - (p[:, 2] - win["Zc"]) * win["k"]).astype(np.int64)
            order = np.argsort(-p[:, 1])                                   # lowest (largest y) first, so the highest point is drawn last
            sx, sy, c = sx[order], sy[order], c[order]
            o = np.arange(psize) - (psize - 1) // 2
            dx, dy = np.meshgrid(o, o)
            ix, iy = (sx[:, None] + dx.ravel()[None]).ravel(), (sy[:, None] + dy.ravel()[None]).ravel()
            cc = np.repeat(c, psize * psize, axis=0)
            ok = (ix >= 0) & (ix < pw) & (iy >= 0) & (iy < ph)
            img[iy[ok], ix[ok]] = cc[ok]
    return img


# ---- dragging -----------------------------------------------------------------------------------------------------------------
def drag_rgb(P, uv, K):
    """A keypoint dragged in the RGB view: new pixel position at the same depth."""
    z = float(P[2])
    return np.array([(uv[0] - K[2]) * z / K[0], (uv[1] - K[3]) * z / K[1], z])


def drag_topdown(P, X, Z, K, depth_only: bool):
    """A keypoint dragged in the top-down view. Free: new x and z, height unchanged (the point also moves in the RGB view).
    Depth only: stays on its camera ray, so it keeps its pixel position and only its distance changes."""
    Z = max(float(Z), 100.0)
    if not depth_only:
        return np.array([X, float(P[1]), Z])
    u, v = K[0] * P[0] / P[2] + K[2], K[1] * P[1] / P[2] + K[3]
    return np.array([(u - K[2]) * Z / K[0], (v - K[3]) * Z / K[1], Z])


def nearest_keypoint(screens, mouse, radius=14.0):
    """screens: list over fish of (6, 2) screen positions -> (fish, keypoint) of the one nearest to the mouse within `radius`, or None."""
    best, arg = radius, None
    for fi, S in enumerate(screens):
        d = np.linalg.norm(np.asarray(S) - mouse, axis=1)
        k = int(d.argmin())
        if d[k] < best:
            best, arg = d[k], (fi, k)
    return arg


# ---- timeline strip -----------------------------------------------------------------------------------------------------------
def strip_image(states, pos, w, h):
    """One column of colour per list entry (state), the current entry marked in white. -> (h, w, 3) uint8 RGB."""
    img = np.empty((h, w, 3), np.uint8)
    img[:] = BG
    n = len(states)
    if not n:
        return img
    col = np.minimum((np.arange(w) * n) // w, n - 1)
    rgb = np.array([STATE_RGB[s] for s in states], np.uint8)
    img[4:h - 4] = rgb[col][None]
    x = int(pos * w / n)
    img[:, max(0, x - 1):x + 2] = 255
    return img


def pos_from_x(x, n, w):
    return int(np.clip(x * n // max(w, 1), 0, max(n - 1, 0)))
