"""Tests for the loss-mask shapes in atlantic_salmon_cv/fishnet_mask.py, on the annotated data as it is now (1f model, 640x360 cache).

    python scripts/mask_tests.py widths     how wide are the fish really? (depth-based body width along the skeleton)
    python scripts/mask_tests.py leakage    how much of what the model finds beyond the labels falls inside each mask shape, and how much
                                            of the frame each mask covers
    python scripts/mask_tests.py sheet      pictures: each mask shape drawn on a handful of frames -> outputs/mask_tests/

Reads only the frame cache and the labels (outputs/annotations + confirmed working files); needs no GPU except `leakage`, which runs the
1f weights over every labelled frame once and keeps the detections in outputs/mask_tests/detections.npz.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from atlantic_salmon_cv.fishnet_data import discover_sources, frame_file, read_cache_entry  # noqa: E402
from atlantic_salmon_cv.fishnet_mask import HALF_WIDTH, downsample_depth, fish_mask, project  # noqa: E402
from atlantic_salmon_cv.paths import OUTPUTS_DIR  # noqa: E402

OUT = OUTPUTS_DIR / "mask_tests"
STRIDE = 4
KINDS = {
    "box 15%": dict(kind="box", margin=0.15),
    "capsule 0.08": dict(kind="capsule", width=0.08),
    "capsule 0.10": dict(kind="capsule", width=0.10),
    "taper": dict(kind="taper"),
    "taper x1.5": dict(kind="taper", grow=1.5),
    "taper + depth gate": dict(kind="taper_depth"),
    "taper x1.5 + depth gate": dict(kind="taper_depth", grow=1.5),
}


def frames():
    """(source, frame, fish list, rgb, depth, K) for every labelled frame that is in the cache."""
    for s in discover_sources(log=lambda *a: None):
        for i in s.labeled:
            p = frame_file(s, i)
            if p.exists():
                rgb, d, K = read_cache_entry(p)
                yield s, i, [np.asarray(P, float) for P in s.frames[i]], rgb, d, K


def cmd_widths(a):
    """Measure the body half-width at the middle four keypoints: walk out from the keypoint's pixel, perpendicular to the skeleton, while the
    depth stays within 100 mm of the surface reading at the keypoint; stop at a hole run, a jump, or 0.35 fork lengths. Neighbouring fish at
    the same depth make the numbers too large, so read the medians, not the maxima."""
    res = {k: [] for k in range(6)}
    n = 0
    for s, i, fish, rgb, d, K in frames():
        for P in fish:
            uv = project(P, K)
            fork_px = np.linalg.norm(uv[0] - uv[-1])
            fork_mm = np.linalg.norm(P[0] - P[-1])
            for k in range(1, 5):
                t = uv[k + 1] - uv[k - 1]
                t = t / (np.linalg.norm(t) + 1e-9)
                nrm = np.array([-t[1], t[0]])
                u, v = np.round(uv[k]).astype(int)
                if not (3 <= u < d.shape[1] - 3 and 3 <= v < d.shape[0] - 3):
                    continue
                w = d[v - 2: v + 3, u - 2: u + 3]
                w = w[w > 0]
                if len(w) < 5:
                    continue
                ref = np.median(w)
                half = []
                for sign in (1, -1):
                    run = 0
                    last = 0.0
                    for r in np.arange(1, 0.35 * fork_px, 1.0):
                        x, y = np.round(uv[k] + sign * nrm * r).astype(int)
                        if not (0 <= x < d.shape[1] and 0 <= y < d.shape[0]):
                            break
                        z = d[y, x]
                        if z <= 0:
                            run += 1
                            if run > 6:
                                break
                            continue
                        run = 0
                        if abs(z - ref) > 100:
                            break
                        last = r
                    half.append(last)
                res[k].append([h / fork_px for h in half])
            n += 1
    print(f"{n} fish measured; half-width / fork length (depth-consistent extent each side), per keypoint")
    print("kp   n   p25  median  p75  | current guess")
    for k in range(1, 5):
        v = np.array(res[k]).ravel()
        print(f"{k + 1}  {len(res[k]):3d}  {np.percentile(v, 25):.3f}  {np.median(v):.3f}  {np.percentile(v, 75):.3f} | {HALF_WIDTH[k]:.3f}")


def detect_all():
    import torch
    from atlantic_salmon_cv.fish_model import decode, infer, load_checkpoint
    cache = OUT / "detections.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["det"].item()
    model, cfg = load_checkpoint(OUTPUTS_DIR / "fishnet" / "fishnet_main_1f.pt")
    det = {}
    for s, i, fish, rgb, d, K in frames():
        p = infer(model, cfg, rgb, d, K)
        det[(s.key, i)] = [(P, sc) for P, sc in decode(p, thr=0.1)]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, det=np.array(det, dtype=object))
    del model
    torch.cuda.empty_cache()
    return det


def cmd_leakage(a):
    det = detect_all()
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {k: dict(area=[], extra_in=0, extra_kp=[]) for k in KINDS}
    n_extra = 0
    n_frames = 0
    for s, i, fish, rgb, d, K in frames():
        n_frames += 1
        ow, oh = rgb.shape[1] // STRIDE, rgb.shape[0] // STRIDE
        dc = downsample_depth(d, STRIDE)
        # detections that are not one of the labelled fish: the model's guess at fish that were not annotated
        extra = []
        for P, sc in det[(s.key, i)]:
            if sc < a.thr:
                continue
            if any(np.linalg.norm(P - G, axis=1).mean() < 150 for G in fish):
                continue
            if any(np.linalg.norm(P - E, axis=1).mean() < 100 for E, _ in extra):
                continue
            extra.append((P, sc))
        n_extra += len(extra)
        for name, kw in KINDS.items():
            m = fish_mask(fish, K, ow, oh, STRIDE, depth_cells=dc, **kw)
            stats[name]["area"].append(m.mean())
            for P, _ in extra:
                uv = np.round(project(P, K) / STRIDE - 0.5).astype(int)
                ok = (uv[:, 0] >= 0) & (uv[:, 0] < ow) & (uv[:, 1] >= 0) & (uv[:, 1] < oh)
                inside = np.zeros(6, bool)
                inside[ok] = m[uv[ok, 1], uv[ok, 0]]
                stats[name]["extra_kp"].append(inside.mean())
                stats[name]["extra_in"] += inside.mean() > 0.5
    # a second proxy that needs no model: in frames with several labelled fish, how much of fish B lies inside fish A's mask. A fish that
    # is unlabelled but sits next to a labelled one would be swallowed the same way.
    pair = {k: [] for k in KINDS}
    for s, i, fish, rgb, d, K in frames():
        if len(fish) < 2:
            continue
        ow, oh = rgb.shape[1] // STRIDE, rgb.shape[0] // STRIDE
        dc = downsample_depth(d, STRIDE)
        for name, kw in KINDS.items():
            for x, A in enumerate(fish):
                m = fish_mask([A], K, ow, oh, STRIDE, depth_cells=dc, **kw)
                for y, B in enumerate(fish):
                    if x != y:
                        uv = np.round(project(B, K) / STRIDE - 0.5).astype(int)
                        ok = (uv[:, 0] >= 0) & (uv[:, 0] < ow) & (uv[:, 1] >= 0) & (uv[:, 1] < oh)
                        ins = np.zeros(6, bool)
                        ins[ok] = m[uv[ok, 1], uv[ok, 0]]
                        pair[name].append(ins.mean())
    print(f"{n_frames} labelled frames; {n_extra} model detections (score >= {a.thr}) that match no labelled fish")
    print("The model was trained with those fish as negatives, so it finds fewer of them than a fresh model would.")
    print(f"{'mask':26s} frame covered   extra fish mostly inside   extra-fish keypoints inside")
    for name, st in stats.items():
        print(f"{name:26s} {100 * np.mean(st['area']):5.1f}%          {st['extra_in']:3d} of {n_extra}              "
              f"{100 * np.mean(st['extra_kp']) if st['extra_kp'] else 0:5.1f}%        other labelled fish inside: {100 * np.mean(pair[name]):4.1f}% of its keypoints")


def cmd_sheet(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    pool = list(frames())
    multi = [x for x in pool if len(x[2]) >= 2]
    pick = [pool[j] for j in rng.choice(len(pool), a.n - 3, replace=False)] + [multi[j] for j in rng.choice(len(multi), 3, replace=False)]
    kinds = ["box 15%", "taper", "taper + depth gate"]
    rows = []
    for s, i, fish, rgb, d, K in pick:
        ow, oh = rgb.shape[1] // STRIDE, rgb.shape[0] // STRIDE
        dc = downsample_depth(d, STRIDE)
        tiles = []
        for name in kinds:
            m = fish_mask(fish, K, ow, oh, STRIDE, depth_cells=dc, **KINDS[name])
            big = cv2.resize(m.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            t = rgb.copy()
            t[~big] = (t[~big] * 0.25).astype(np.uint8)                 # dimmed = ignored by the loss
            for P in fish:
                uv = project(P, K).astype(int)
                for k in range(5):
                    cv2.line(t, tuple(uv[k]), tuple(uv[k + 1]), (255, 255, 255), 1, cv2.LINE_AA)
                for q in uv:
                    cv2.circle(t, tuple(q), 3, (0, 220, 255), -1, cv2.LINE_AA)
            cv2.putText(t, f"{name}  ({100 * m.mean():.0f}%)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        rows.append(np.hstack(tiles))
    for j in range(0, len(rows), 4):
        cv2.imwrite(str(OUT / f"sheet_{j // 4 + 1}.jpg"), np.vstack(rows[j:j + 4]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(OUT, len(rows), "rows")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("widths").set_defaults(fn=cmd_widths)
    lk = sub.add_parser("leakage")
    lk.add_argument("--thr", type=float, default=0.2)
    lk.set_defaults(fn=cmd_leakage)
    sh = sub.add_parser("sheet")
    sh.add_argument("--n", type=int, default=8)
    sh.add_argument("--seed", type=int, default=0)
    sh.set_defaults(fn=cmd_sheet)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
