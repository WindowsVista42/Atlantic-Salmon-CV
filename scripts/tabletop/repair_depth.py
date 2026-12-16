"""Repair 'belt showing through the fish' holes in stereo depth maps.

Units: whatever the .npy uses (metres for your rig). All thresholds are in METRES; pass --tol_mm for mm arrays.

Why not a windowed median: a hole larger than the window (about 20+ px here) is its own median, so it looks normal
and is never detected, and its rim is 'repaired' toward the hole value. This version re-estimates the fish surface
WITHOUT the suspect pixels (normalized convolution, iterated), so holes of any size are found, and fills them from fish
pixels only (never background).

Folder mode: python repair_depth.py --depth_dir DEPTHS --mask_dir MASKS --out_dir fixed   (pairs depth_007.npy with mask_007.png)
Usage:  python repair_depth.py --manifest manifest.csv --root DATA --out_dir repaired_depth
Writes <image_id>_depth.npy, _visible.png, _holes.png and manifest_repaired.csv (depth_path now points at the repaired file,
original kept in depth_path_orig). Run it BEFORE weight_model.py / train.py --use_depth.
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, binary_fill_holes, binary_dilation, label


def detect_holes(depth, mask, tol=0.015, sigma=12, iters=6, max_edge_frac=0.5, min_px=4):
    d = depth.astype(np.float32)
    mask = mask.astype(bool)
    ok = mask & np.isfinite(d) & (d > 0)
    dd = np.where(ok, d, 0.0)
    good = ok.copy()
    bad = np.zeros_like(ok)
    for _ in range(iters):
        w = good.astype(np.float32)
        s = gaussian_filter(dd * w, sigma) / np.maximum(gaussian_filter(w, sigma), 1e-6)
        bad = ok & (d - s > tol)                  # too far: belt showing through
        bad |= ok & (s - d > 3 * tol)             # spikes toward the camera (looser: eyes/gills are real relief)
        good = ok & ~binary_dilation(bad, iterations=2)
    cand = (mask & ~ok) | bad                     # also NaN / zero pixels inside the mask
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool) & mask
    cand = binary_fill_holes(cand) & mask
    # components hugging the outline are fins / mask-edge error, not holes: leave them alone
    edge = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    lab, n = label(cand)
    keep = np.zeros_like(cand)
    for i in range(1, n + 1):
        c = lab == i
        if c.sum() >= min_px and (c & edge).sum() / c.sum() <= max_edge_frac:
            keep |= c
    return keep


def fill_holes(depth, holes, mask):
    d = depth.astype(np.float32)
    mask = mask.astype(bool)
    src = mask & np.isfinite(d) & (d > 0) & ~cv2.dilate(holes.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    dd = np.where(src, d, 0.0)
    out, todo = d.copy(), holes.copy()
    for s in (3, 6, 12, 24, 48):                  # grow the scale until every hole pixel has support
        w = src.astype(np.float32)
        den = gaussian_filter(w, s)
        est = gaussian_filter(dd * w, s) / np.maximum(den, 1e-6)
        ok = todo & (den > 0.15)
        out[ok] = est[ok]
        todo &= ~ok
    return out


def repair_depth(depth, mask, tol=0.015, **kw):
    mask = mask.astype(bool)
    holes = detect_holes(depth, mask, tol=tol, **kw)
    return fill_holes(depth, holes, mask), holes


def visualize_depth(depth, vmin, vmax):
    valid = np.isfinite(depth) & (depth > 0)
    n = np.zeros(depth.shape, np.uint8)
    n[valid] = (255 * np.clip((depth[valid] - vmin) / (vmax - vmin), 0, 1)).astype(np.uint8)
    vis = cv2.applyColorMap(255 - n, cv2.COLORMAP_JET)
    vis[~valid] = (55, 55, 55)
    return vis


def run_folder(a, tol):
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    masks = {}
    if a.mask_dir:
        for p in Path(a.mask_dir).iterdir():
            if p.suffix.lower() in (".png", ".jpg", ".bmp"):
                masks[p.stem.split("_")[-1]] = p
    rows = []
    for p in sorted(Path(a.depth_dir).glob("*.npy")):
        key = p.stem.split("_")[-1]
        depth = np.load(p).squeeze()
        if key in masks:
            mask = cv2.imread(str(masks[key]), cv2.IMREAD_GRAYSCALE) > 0
            if mask.shape != depth.shape:
                mask = cv2.resize(mask.astype(np.uint8), depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        else:
            print(f"no mask for {p.name}: skipped"); continue
        rep, holes = repair_depth(depth, mask, tol=tol)
        v = np.isfinite(depth) & (depth > 0)
        np.save(out / p.name, rep)                                    # same file name as the input
        cv2.imwrite(str(out / (p.stem + "_visible.png")), visualize_depth(rep, depth[v].min(), depth[v].max()))
        cv2.imwrite(str(out / (p.stem + "_holes.png")), holes.astype(np.uint8) * 255)
        rows.append((p.name, int(holes.sum())))
    pd.DataFrame(rows, columns=["file", "n_hole_px"]).to_csv(out / "repair_log.csv", index=False)
    n = [r[1] for r in rows]
    print(f"repaired {len(rows)} files -> {out}  (hole px: median {int(np.median(n))}, max {max(n)}). See {out}/repair_log.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest")
    ap.add_argument("--depth_dir", help="folder of *.npy depth maps (folder mode, no manifest needed)")
    ap.add_argument("--mask_dir", help="folder of masks; a mask is paired by the trailing number/name, e.g. depth_007.npy <-> mask_007.png")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out_dir", default="repaired_depth")
    ap.add_argument("--tol_mm", type=float, default=15.0, help="deviation from the fish surface that counts as a hole")
    ap.add_argument("--units", choices=["m", "mm"], default="m", help="units of the depth .npy")
    a = ap.parse_args()
    tol = a.tol_mm / 1000.0 if a.units == "m" else a.tol_mm

    if a.depth_dir:
        return run_folder(a, tol)
    assert a.manifest, "give --manifest or --depth_dir"
    df = pd.read_csv(a.manifest)
    rd = df[df.depth_path.fillna("") != ""]
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    df["depth_path_orig"] = df.depth_path
    df["n_hole_px"] = 0
    for i, r in rd.iterrows():
        depth = np.load(Path(a.root) / r.depth_path).squeeze()
        mask = cv2.imread(str(Path(a.root) / r.mask_path), cv2.IMREAD_GRAYSCALE) > 0
        if mask.shape != depth.shape:
            mask = cv2.resize(mask.astype(np.uint8), depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        rep, holes = repair_depth(depth, mask, tol=tol)
        v = np.isfinite(depth) & (depth > 0)
        np.save(out / f"{r.image_id}_depth.npy", rep)
        cv2.imwrite(str(out / f"{r.image_id}_visible.png"), visualize_depth(rep, depth[v].min(), depth[v].max()))
        cv2.imwrite(str(out / f"{r.image_id}_holes.png"), holes.astype(np.uint8) * 255)
        df.loc[i, "depth_path"] = str((out / f"{r.image_id}_depth.npy").resolve())
        df.loc[i, "n_hole_px"] = int(holes.sum())
    df.to_csv("manifest_repaired.csv", index=False)
    hp = df.loc[rd.index, "n_hole_px"]
    print(f"repaired {len(rd)} depth maps; hole pixels: median {int(hp.median())}, max {int(hp.max())}. "
          f"Check the largest ones by eye in {out}/*_holes.png")


if __name__ == "__main__":
    main()
