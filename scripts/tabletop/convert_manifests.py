"""
Convert the two project manifests (final_rgb.csv, final_rgbd.csv) into the unified manifest.csv that
prepare_manifest.py expects, and run label sanity checks.

  python convert_manifests.py --root DATA \
      --rgb_csv  final_rgb.csv  --rgb_img_dir rgb/images --rgb_mask_dir rgb/masks \
      --rgbd_csv final_rgbd.csv --rgbd_left_dir rgbd/left --rgbd_depth_dir rgbd/depth_raft_npy --rgbd_mask_dir rgbd/masks \
      --out DATA/manifest.csv

Directories are relative to --root and hold the files named in the CSVs (img_001.jpg, mask_001.png,
left_001.npy, depth_001.npy ...). Either dataset can be omitted. Then:

  python prepare_manifest.py --manifest DATA/manifest.csv --root DATA --out DATA/manifest_prepared.csv

Column mapping
  RGB   img_filename -> rgb_path   mask_filename -> mask_path   tail_fork_x/y -> fork_x/y
        (the CSV's `fish_id` is really the image name, so it becomes the image id; one row = one fish)
  RGB-D LeftImage -> rgb_path (.npy)   Depth -> depth_path (.npy)   Mask -> mask_path
        height_cm / thickness_cm are carried over; RightImage / DepthView are not used.

Checks (written to the `qc_flags` column and to qc_report.csv)
  snout_right_of_fork          snout x > fork x: either the fish faces right or the two labels are swapped. LOOK AT IT.
  scale_outlier                length_cm / snout-fork pixels is >25% off the dataset median (bad length, bad keypoint,
                               or a different camera distance / resolution)
  weight_length_implausible    Fulton K = 100*W/L^3 outside 0.7-1.9  -> label_ok = 0 (kept for the network, skipped
                               by weight_model.py)
  ambiguous_photo_match        the photo-hash match had a runner-up within 10 of the best (the CSV's own claim agrees,
                               so this is only a soft warning)
  manual_match / duplicate_match
  height_ratio_outlier         (RGB-D) height_cm / length_cm >25% off the median
  mask_size_mismatch           mask resolution differs from the image resolution (handled automatically)
  missing_file / keypoint_outside_image   hard errors -> row dropped
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fish_data import image_size, resolve


def rel(d, f):
    return f if not d else f"{str(d).rstrip('/')}/{f}"


def load_rgb(a):
    d = pd.read_csv(a.rgb_csv, index_col=0).reset_index(drop=True)
    stem = d.img_filename.str.replace(r"\.\w+$", "", regex=True)
    out = pd.DataFrame({
        "image_id": "rgb_" + stem,
        "fish_id": "rgb_" + stem,
        "dataset": "rgb",
        "rgb_path": [rel(a.rgb_img_dir, f) for f in d.img_filename],
        "depth_path": "",
        "mask_path": [rel(a.rgb_mask_dir, f) for f in d.mask_filename],
        "snout_x": d.snout_x, "snout_y": d.snout_y, "fork_x": d.tail_fork_x, "fork_y": d.tail_fork_y,
        "weight_g": d.weight_g, "length_cm": d.length_cm,
        "thickness_cm": np.nan, "height_cm": np.nan,
        "session": d.date.str[:10] + (("_" + d.enclosure.astype(str)) if "enclosure" in d.columns else ""),
        "date": d.date,
    })
    n = len(d)
    has = lambda *cols: all(x in d.columns for x in cols)
    out["_amb"] = ((d.runner_up_distance - d.distance) < 10).fillna(False).values if has("runner_up_distance", "distance") else np.zeros(n, bool)
    out["_manual"] = (d.method == "manual").values if has("method") else np.zeros(n, bool)
    out["_dup"] = d.also_matched_by.notna().values if has("also_matched_by") else np.zeros(n, bool)
    return out


def load_rgbd(a):
    d = pd.read_csv(a.rgbd_csv, index_col=0).reset_index(drop=True)
    # id = the file number in left_NNN.png (stable even if rows are removed); fall back to fish_id
    num = d.LeftImage.str.extract(r"(\d+)")[0].astype(int) if "LeftImage" in d.columns else d.fish_id.astype(int)
    ids = "rgbd_" + num.map("{:03d}".format)
    mdir = a.rgbd_mask_dir or a.rgbd_dir
    ldir = a.rgbd_left_dir or a.rgbd_dir
    ddir = a.rgbd_depth_dir or a.rgbd_dir
    out = pd.DataFrame({
        "image_id": ids, "fish_id": ids, "dataset": "rgbd",
        "rgb_path": [rel(ldir, f) for f in d.LeftImage],
        "depth_path": [rel(ddir, f) for f in d.Depth],
        "mask_path": [rel(mdir, f) for f in d.Mask],
        "snout_x": d.snout_x, "snout_y": d.snout_y, "fork_x": d.tail_fork_x, "fork_y": d.tail_fork_y,
        "weight_g": d.weight_g, "length_cm": d.length_cm,
        "thickness_cm": d.thickness_cm * a.thickness_scale, "height_cm": d.height_cm,
        "session": d.date.str[:10] + "_rgbd",
        "date": d.date,
    })
    for c in ["_amb", "_manual", "_dup"]:
        out[c] = False
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--rgb_csv")
    ap.add_argument("--rgb_img_dir", default="")
    ap.add_argument("--rgb_mask_dir", default="")
    ap.add_argument("--rgbd_csv")
    ap.add_argument("--rgbd_dir", default="", help="fallback folder for left/depth/mask files")
    ap.add_argument("--rgbd_left_dir", default="", help="e.g. rgbd/left")
    ap.add_argument("--rgbd_depth_dir", default="", help="e.g. rgbd/depth_raft_npy")
    ap.add_argument("--rgbd_mask_dir", default="")
    ap.add_argument("--thickness_scale", type=float, default=1.0,
                    help="multiply the RGB-D thickness column by this (2.54 if it was recorded in inches)")
    ap.add_argument("--out", default="manifest.csv")
    ap.add_argument("--drop_flags", default="missing_file,keypoint_outside_image",
                    help="comma list: rows with these flags are removed")
    ap.add_argument("--label_ok_exclude", default="weight_length_implausible",
                    help="comma list: rows with these flags get label_ok=0 (excluded from the weight stage only)")
    ap.add_argument("--k_range", nargs=2, type=float, default=[0.5, 1.9], help="plausible Fulton K range")
    ap.add_argument("--fixes_csv", help="label corrections: columns image_id plus any of length_cm, weight_g, snout_x, "
                    "snout_y, fork_x, fork_y, thickness_cm, height_cm. Applied before the QC checks; rows get 'label_fixed'.")
    ap.add_argument("--scale_csv", help="true per-image scale from a ruler: columns image_id, cm_per_px "
                    "(or ruler_x1,ruler_y1,ruler_x2,ruler_y2,ruler_cm in the keypoint pixel space). Fills cm_per_px; "
                    "images without a row keep the dataset proxy scale.")
    a = ap.parse_args()
    assert a.rgb_csv or a.rgbd_csv, "give at least one of --rgb_csv / --rgbd_csv"

    parts = [load_rgb(a)] if a.rgb_csv else []
    parts += [load_rgbd(a)] if a.rgbd_csv else []
    df = pd.concat(parts, ignore_index=True)
    assert df.image_id.is_unique, "image ids are not unique"
    # same date + identical length AND weight: almost certainly the same fish photographed/weighed twice.
    # They get one fish_id so the split keeps them together.
    key = df.date.astype(str).str[:10] + "|" + df.length_cm.astype(str) + "|" + df.weight_g.astype(str)
    grp = key.map(key.value_counts()) > 1
    first = df.groupby(key).image_id.transform("first")
    df.loc[grp, "fish_id"] = first[grp]
    df["_samefish"] = grp.values
    if grp.any():
        print("same-fish candidates (shared fish_id):", df.loc[grp, ["image_id", "length_cm", "weight_g"]].values.tolist())
    df["_fixed"] = False
    df[["snout_x", "snout_y", "fork_x", "fork_y"]] = df[["snout_x", "snout_y", "fork_x", "fork_y"]].astype(float)
    if a.fixes_csv:
        fx = pd.read_csv(a.fixes_csv)
        for _, r in fx.iterrows():
            m = df.image_id == r.image_id
            assert m.any(), f"fixes_csv: unknown image_id {r.image_id}"
            for c in fx.columns:
                if c != "image_id" and pd.notna(r[c]):
                    df.loc[m, c] = r[c]
            df.loc[m, "_fixed"] = True
        print(f"applied label fixes to {int(df._fixed.sum())} rows")

    # ---- image / mask sizes (needs the files)
    exists = np.array([resolve(a.root, p).exists() for p in df.rgb_path])
    files_present = exists.any()
    df["img_w"], df["img_h"] = np.nan, np.nan
    flags = [[] for _ in range(len(df))]

    def add(cond, name):
        for i in np.flatnonzero(np.asarray(cond)):
            flags[i].append(name)

    if not files_present:
        print(f"First expected image path: {resolve(a.root, df.rgb_path.iloc[0])}  (cwd: {Path.cwd()}). "
              "Check --root and the folder arguments: the CSV paths are NOT relative to --root, only the image/mask/depth folders are.")
        print(f"WARNING: none of the image files were found under --root {a.root}. Image sizes are unknown, so the "
              "per-width scale correction and the file checks are skipped. Re-run once the files are in place.")
    else:
        miss = []
        for i, r in df.iterrows():
            ps = [r.rgb_path, r.mask_path] + ([r.depth_path] if r.depth_path else [])
            if not all(resolve(a.root, p).exists() for p in ps):
                miss.append(i)
                continue
            w, h = image_size(resolve(a.root, r.rgb_path))
            df.loc[i, ["img_w", "img_h"]] = w, h
            mw, mh = image_size(resolve(a.root, r.mask_path))
            if (mw, mh) != (w, h):
                flags[i].append("mask_size_mismatch")
                # annotations live in the mask's pixel space; if the photo is the same picture at another
                # resolution (same aspect ratio), bring the keypoints into the photo's space
                if abs(mw / mh - w / h) < 0.01:
                    f = w / mw
                    for c in ["snout_x", "snout_y", "fork_x", "fork_y"]:
                        df.loc[i, c] = df.loc[i, c] * f
                    r = df.loc[i]
                    flags[i].append("kp_rescaled_from_mask")
            if not (0 <= r.snout_x < w and 0 <= r.fork_x < w and 0 <= r.snout_y < h and 0 <= r.fork_y < h):
                flags[i].append("keypoint_outside_image")
        add(np.isin(np.arange(len(df)), miss), "missing_file")

    # ---- label checks
    px = np.hypot(df.fork_x - df.snout_x, df.fork_y - df.snout_y)
    add(df.snout_x > df.fork_x, "snout_right_of_fork")
    df["_sg"] = np.where(df.dataset == "rgbd", df.session, "all")
    for (ds, _sg), g in df.groupby(["dataset", "_sg"]):
        have_w = g.img_w.notna().all()
        metric = (g.length_cm * g.img_w / px[g.index]) if have_w else (g.length_cm / px[g.index])
        r = metric / metric.median()
        add(df.index.isin(g.index[(r < 0.75) | (r > 1.25)]), "scale_outlier")
    K = 100 * df.weight_g / df.length_cm ** 3
    add((K < a.k_range[0]) | (K > a.k_range[1]), "weight_length_implausible")
    add(df._amb, "ambiguous_photo_match")
    add(df._manual, "manual_match")
    add(df._dup, "duplicate_match")
    d2 = df[df.dataset == "rgbd"]
    if len(d2):
        hl = d2.height_cm / d2.length_cm
        add(df.index.isin(d2.index[(hl / hl.median() - 1).abs() > 0.25]), "height_ratio_outlier")

    add(df._fixed, "label_fixed")
    add(df._samefish, "same_fish_candidate")
    df["cm_per_px"] = np.nan
    df["scale_source"] = ""
    if a.scale_csv:
        sc = pd.read_csv(a.scale_csv)
        if "cm_per_px" not in sc.columns:
            sc["cm_per_px"] = sc.ruler_cm / np.hypot(sc.ruler_x2 - sc.ruler_x1, sc.ruler_y2 - sc.ruler_y1)
        mp = dict(zip(sc.image_id, sc.cm_per_px))
        unknown = set(mp) - set(df.image_id)
        assert not unknown, f"scale_csv: unknown image_id {sorted(unknown)[:5]}"
        df["cm_per_px"] = df.image_id.map(mp)
        df.loc[df.cm_per_px.notna(), "scale_source"] = "ruler"
        print(f"ruler scale supplied for {int(df.cm_per_px.notna().sum())} images")
    df["fulton_K"] = K.round(3)
    df["qc_flags"] = [";".join(f) for f in flags]
    drop = set(filter(None, a.drop_flags.split(",")))
    bad_label = set(filter(None, a.label_ok_exclude.split(",")))
    df["label_ok"] = [0 if bad_label & set(f) else 1 for f in flags]
    dropped = df[[bool(drop & set(f)) for f in flags]]
    df = df.drop(index=dropped.index)

    keep = ["image_id", "fish_id", "dataset", "session", "rgb_path", "depth_path", "mask_path",
            "snout_x", "snout_y", "fork_x", "fork_y", "weight_g", "length_cm", "thickness_cm", "height_cm",
            "img_w", "img_h", "cm_per_px", "scale_source", "label_ok", "qc_flags", "fulton_K", "date"]
    df[keep].to_csv(a.out, index=False)
    qc = df[df.qc_flags != ""][["image_id", "dataset", "session", "qc_flags", "length_cm", "weight_g", "fulton_K"]]
    qc_path = Path(a.out).with_name("qc_report.csv")
    qc.to_csv(qc_path, index=False)

    print(f"wrote {a.out}: {len(df)} rows ({dropped.shape[0]} dropped for {sorted(drop)})")
    print(df.groupby("dataset").agg(rows=("image_id", "count"), sessions=("session", "nunique"),
                                    label_ok=("label_ok", "sum")).to_string())
    counts = pd.Series([x for f in df.qc_flags for x in f.split(";") if x]).value_counts()
    print("\nQC flag counts:\n" + (counts.to_string() if len(counts) else "  none"))
    print(f"\nflagged rows -> {qc_path}  (open those images first and check the keypoints and the weight/length)")


if __name__ == "__main__":
    main()
