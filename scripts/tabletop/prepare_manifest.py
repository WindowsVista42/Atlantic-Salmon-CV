"""
Validate the manifest, fill cm_per_px if missing, and create leakage-free splits.

  python prepare_manifest.py --manifest manifest.csv --root /path/to/data --out manifest_prepared.csv

Splits: ~20% of FISH (grouped by fish_id) go to 'test' and are never used for training or model
selection. The rest is 'dev', divided into 5 folds (also grouped by fish_id), stratified by
dataset and weight bin, so every fold covers the whole size range of both datasets.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from fish_data import image_size, load_manifest, resolve

REQUIRED = ["image_id", "fish_id", "dataset", "rgb_path", "mask_path", "snout_x", "snout_y",
            "fork_x", "fork_y", "weight_g", "length_cm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="manifest_prepared.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--skip_file_checks", action="store_true")
    ap.add_argument("--rgb_scale_per_session", action="store_true",
                    help="calibrate the RGB scale separately for each session with >= --min_session_n images. Removes the "
                         "session-to-session framing differences (some sessions were shot ~20%% farther away), BUT the scale "
                         "is fitted on that session's own length labels, so length/weight results are an ORACLE-SCALE upper "
                         "bound: what you would get if every session had a ruler. A new session in deployment has no such scale.")
    ap.add_argument("--min_session_n", type=int, default=5)
    ap.add_argument("--depth_scale", nargs="*", default=[], metavar="SESSION=FACTOR",
                    help="multiply the depth-derived heights of a session by FACTOR, e.g. 2026-12-04_rgbd=1.25 "
                         "(use when one rig's depth maps are systematically scaled; see the 'By session' table of weight_model.py)")
    ap.add_argument("--test_sessions", default="", help="comma-separated session names to hold out as the TEST set "
                    "(tests camera/lighting/day shift). Datasets whose sessions are not listed keep the random split.")
    a = ap.parse_args()

    df = load_manifest(a.manifest)
    miss = [c for c in REQUIRED if c not in df.columns]
    assert not miss, f"manifest is missing columns: {miss}"
    assert df.image_id.is_unique, "image_id must be unique"
    for c in ["snout_x", "snout_y", "fork_x", "fork_y", "weight_g", "length_cm"]:
        assert df[c].notna().all(), f"NaN values in required column {c}"

    # ---- file / keypoint sanity checks
    if not a.skip_file_checks:
        bad = []
        for r in df.itertuples():
            missing_file = False
            for col in ["rgb_path", "mask_path"] + (["depth_path"] if r.depth_path else []):
                if not resolve(a.root, getattr(r, col)).exists():
                    bad.append((r.image_id, f"missing file: {col}"))
                    missing_file = True
            if not missing_file:
                w, h = image_size(resolve(a.root, r.rgb_path))
                if not (0 <= r.snout_x < w and 0 <= r.fork_x < w and 0 <= r.snout_y < h and 0 <= r.fork_y < h):
                    bad.append((r.image_id, "keypoint outside image"))
        assert not bad, f"{len(bad)} problems, e.g. {bad[:5]}"

    # ---- pixel -> cm scale
    # One scale per dataset (= per camera rig). If image widths are known (img_w column, filled by
    # convert_manifests.py) the scale is expressed per image WIDTH, so photos saved at a different
    # resolution but with the same field of view (e.g. 2000 px vs 4000 px wide) get the right cm/px.
    px = np.hypot(df.fork_x - df.snout_x, df.fork_y - df.snout_y)
    if "cm_per_px" not in df.columns:
        df["cm_per_px"] = np.nan
    if "img_w" not in df.columns:
        df["img_w"] = np.nan
    # RGB-D: one scale per SESSION (a session = one rig setup; the camera/zoom/resolution can change between sessions,
    # e.g. your 2026-12-04 batch is 0.045 cm/px vs 0.082 cm/px before). RGB photos: one width-normalised scale.
    sess = df.get("session", pd.Series("x", index=df.index)).astype(str)
    big = sess.map(sess.value_counts()) >= a.min_session_n
    per = (df.dataset == "rgbd") | (a.rgb_scale_per_session & big)
    df["_sg"] = np.where(per, sess, "all")
    for (ds, sg), g in df.groupby(["dataset", "_sg"]):
        todo = g.index[g.cm_per_px.isna()]
        if len(todo) == 0:
            continue
        use_w = g.img_w.notna().all()
        if use_w:
            frac = (g.length_cm * g.img_w / px[g.index])          # cm per image-width
            k = float(frac.median())
            cv = float(frac.std() / frac.mean())
            df.loc[todo, "cm_per_px"] = k / df.loc[todo, "img_w"]
            how = f"{k:.2f} cm per image width  (-> {k / g.img_w.median():.5f} cm/px at the median width)"
        else:
            ratio = g.length_cm / px[g.index]
            est = float(ratio.median())
            cv = float(ratio.std() / ratio.mean())
            df.loc[todo, "cm_per_px"] = est
            how = f"{est:.5f} cm/px (image widths unknown, so one value for every image)"
        rel_mae = float((px[g.index] * df.loc[g.index, "cm_per_px"] - g.length_cm).abs().mean())
        print(f"[scale] dataset={ds} session={sg}: {how}; spread of the per-image ratio {cv:.1%}; "
              f"snout-fork length error with this scale: MAE {rel_mae:.2f} cm")
        print("        This scale is a PROXY calibrated on your measured lengths. If the camera distance changes "
              "from photo to photo, that spread is real error you cannot remove without a scale reference.")

    # ---- how good are the ruler scales? (independent check: they are NOT fitted to the length labels)
    if "scale_source" in df.columns and (df.scale_source == "ruler").any():
        g = df[df.scale_source == "ruler"]
        pxl = np.hypot(g.fork_x - g.snout_x, g.fork_y - g.snout_y) * g.cm_per_px
        ratio = (pxl / g.length_cm)
        print(f"[ruler-scale check] {len(g)} photos with a ruler scale: snout-fork length from ruler vs hand length: "
              f"MAE {np.abs(pxl - g.length_cm).mean():.2f} cm, mean ratio {ratio.mean():.3f}, spread (sd) {ratio.std():.1%}. "
              "Mean ratio < 1 is expected (snout-fork is shorter than total length; the ruler also lies below the fish's top surface). "
              "The spread is the real per-photo scale error; compare it with the 6-14% of the proxy scale.")
        worst = (ratio - ratio.median()).abs().sort_values(ascending=False).head(6).index
        print("   photos furthest from the typical ratio (re-check their ruler clicks): "
              + ", ".join(f"{df.loc[i, 'image_id']} ({ratio[i]:.2f})" for i in worst))

    # ---- per-session depth scale (default 1.0)
    if "depth_scale" not in df.columns:
        df["depth_scale"] = 1.0
    df["depth_scale"] = df.depth_scale.fillna(1.0)
    for item in a.depth_scale:
        sess_name, val = item.rsplit("=", 1)
        m = df.session.astype(str) == sess_name
        assert m.any(), f"--depth_scale: no rows in session {sess_name}"
        df.loc[m, "depth_scale"] = float(val)
        print(f"[depth_scale] session {sess_name}: x{float(val):.3f} on {int(m.sum())} rows")

    # ---- splits grouped by fish
    rng = np.random.RandomState(a.seed)
    fish = df.groupby("fish_id").agg(dataset=("dataset", "first"), weight=("weight_g", "mean")).reset_index()
    fish["wbin"] = fish.groupby("dataset").weight.transform(lambda s: pd.qcut(s, 4, labels=False, duplicates="drop"))
    fish["strat"] = fish.dataset.astype(str) + "_" + fish.wbin.astype(str)
    # test ~ 1/5 of fish (random), or whole sessions if --test_sessions is given
    sess = df.groupby("fish_id").session.first() if "session" in df.columns else None
    fish["session"] = fish.fish_id.map(sess) if sess is not None else ""
    held = [x for x in a.test_sessions.split(",") if x]
    fish["split"] = "dev"
    if held:
        unknown = set(held) - set(fish.session)
        assert not unknown, f"--test_sessions not found: {sorted(unknown)}"
        fish.loc[fish.session.isin(held), "split"] = "test"
        # datasets with no held-out session still need a random test set
        for ds in fish.dataset.unique():
            if not (fish[(fish.dataset == ds)].split == "test").any():
                g = fish[fish.dataset == ds].reset_index()
                _, ti = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.seed)
                             .split(g, g.strat, groups=g.fish_id))
                fish.loc[g.loc[ti, "index"], "split"] = "test"
        print(f"session holdout: {held} -> test. NOTE: this tests camera/lighting shift only; the same physical "
              "fish can still appear in dev and test (identities are unknown).")
    else:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=a.seed)
        _, test_idx = next(sgkf.split(fish, fish.strat, groups=fish.fish_id))
        fish.loc[test_idx, "split"] = "test"
    dev = fish[fish.split == "dev"].reset_index(drop=True)
    skf = StratifiedGroupKFold(n_splits=a.n_folds, shuffle=True, random_state=a.seed + 1)
    dev["fold"] = -1
    for k, (_, v) in enumerate(skf.split(dev, dev.strat, groups=dev.fish_id)):
        dev.loc[v, "fold"] = k
    fold_map = dict(zip(dev.fish_id, dev.fold))
    split_map = dict(zip(fish.fish_id, fish.split))
    df["split"] = df.fish_id.map(split_map)
    df["fold"] = df.fish_id.map(fold_map).fillna(-1).astype(int)
    df.to_csv(a.out, index=False)

    print(f"\nwrote {a.out}")
    print(df.groupby(["dataset", "split"]).agg(images=("image_id", "count"), fish=("fish_id", "nunique"),
                                               w_mean=("weight_g", "mean")).round(1))
    print("dev folds (images):", df[df.split == "dev"].fold.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
