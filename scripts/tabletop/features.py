"""
Morphometric features from (mask, snout/fork keypoints, optional height map). All outputs in cm / cm^2 / cm^3.

The snout->fork line defines a body axis. t in [0,1] is the position along it (0 = snout, 1 = tail fork).
Silhouette width at each t is estimated by counting mask pixels per slice, which is robust to slight curvature.
"""
import numpy as np

N_BINS = 40
DORSAL_T = (0.30, 0.45)    # rough position of the dorsal fin along snout->fork; used for 'at dorsal fin' features


def extract_features(mask, kps, cm_per_px, hmap_cm=None):
    snout, fork = np.asarray(kps[0], float), np.asarray(kps[1], float)
    v = fork - snout
    L_px = float(np.hypot(*v))
    feats = dict(length_fork_cm=L_px * cm_per_px)
    ys, xs = np.nonzero(mask)
    if L_px < 5 or len(xs) < 50:
        return {**feats, **{k: np.nan for k in ["area_cm2", "body_area_cm2", "max_width_cm", "dorsal_width_cm"]}}
    u = v / L_px
    t = ((xs - snout[0]) * u[0] + (ys - snout[1]) * u[1]) / L_px
    body = (t >= 0) & (t <= 1)

    # width profile: pixels per slice / slice length (in px)
    idx = np.clip((t[body] * N_BINS).astype(int), 0, N_BINS - 1)
    counts = np.bincount(idx, minlength=N_BINS).astype(float)
    width_px = counts / (L_px / N_BINS)
    width_px = np.convolve(np.pad(width_px, 1, mode="edge"), np.ones(3) / 3, mode="valid")   # light smoothing
    centers = (np.arange(N_BINS) + 0.5) / N_BINS
    in_dorsal = (centers >= DORSAL_T[0]) & (centers <= DORSAL_T[1])

    feats.update(
        area_cm2=len(xs) * cm_per_px ** 2,                  # whole silhouette (incl. tail / fins)
        body_area_cm2=int(body.sum()) * cm_per_px ** 2,     # snout -> fork only
        max_width_cm=float(width_px[(centers > 0.1) & (centers < 0.85)].max()) * cm_per_px,
        dorsal_width_cm=float(width_px[in_dorsal].mean()) * cm_per_px,
    )

    if hmap_cm is not None:
        h = hmap_cm[ys, xs]
        hb = h[body]
        in_d = body & (t >= DORSAL_T[0]) & (t <= DORSAL_T[1])
        feats.update(
            mean_h_cm=float(hb.mean()) if len(hb) else np.nan,
            p95_h_cm=float(np.percentile(hb, 95)) if len(hb) else np.nan,
            max_h_cm=float(np.percentile(hb, 99.5)) if len(hb) else np.nan,
            dorsal_h_cm=float(np.percentile(h[in_d], 95)) if in_d.sum() > 10 else np.nan,
            volume_cm3=float(h[body].sum()) * cm_per_px ** 2,   # integral of height above belt over the body
        )
    return feats
