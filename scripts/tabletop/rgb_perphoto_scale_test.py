"""
Experiment: can the RGB photos help the weight model if each training photo gets its own exact scale?

  python rgb_perphoto_scale_test.py --manifest manifest_prepared.csv --features results_final/features_gt_v2_belt_mode.csv --out results_final

Idea
  The weight model is trained only on RGB-D fish (scale from depth). The RGB photos have no good scale, so they are left out.
  For TRAINING photos we do know the fish's hand-measured length, so each photo's own scale = hand length / snout-fork pixels.
  That makes its length, area and widths exact (in cm) for training purposes. This cannot be done on a new photo (no length
  yet), so it is only a way to give the weight model more fish to learn from. The RGB-D fish are always the ones tested.

Variants (all tested on RGB-D fish only)
  rgbd_only    baseline: train on RGB-D fish only (reproduces the current numbers)
  plus_rgb     also train on the dev RGB photos with per-photo scale
  plus_rgb_ind same, plus a 0/1 "is an RGB photo" input, so the model can absorb a constant RGB vs RGB-D weight difference
  rgb_only     train on the dev RGB photos alone (shows how well they transfer)

Tests
  1. repeated 5-fold CV over all RGB-D fish (same splits for every variant; RGB photos always in the training part)
  2. leave-one-session-out: train on RGB photos + one RGB-D session, test on the other session, with and without a
     k-fish offset correction (k weighed fish from the tested session)
  3. the held-out test fish (RGB-D, split == test), trained on dev fish only
Uses ground-truth masks/keypoints (features file from weight_model.py). No new annotation.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fish_data import load_manifest

SETS = {
    "M2": ["length_cm_est", "area_cm2", "max_width_cm"],
    "M3": ["length_cm_est", "area_cm2", "max_width_cm", "dorsal_width_cm"],
}
VARIANTS = ["rgbd_only", "plus_rgb", "plus_rgb_ind", "rgb_only"]
FEATS = ["length_fork_cm", "area_cm2", "body_area_cm2", "max_width_cm", "dorsal_width_cm"]


def load(a):
    df = load_manifest(a.manifest).set_index("image_id", drop=False)
    if "label_ok" in df.columns:
        df = df[df.label_ok != 0]
    gt = pd.read_csv(a.features, index_col="image_id")
    d = df.drop(columns=[c for c in gt.columns if c in df.columns]).join(gt)
    d = d[d[["weight_g", "length_cm", "length_fork_cm", "area_cm2", "max_width_cm", "dorsal_width_cm"]].notna().all(axis=1)].copy()
    d["is_rgb"] = (d.dataset == "rgb").astype(float)
    # per-photo scale for the RGB photos: hand length / snout-fork pixels; rescale the cm features accordingly
    px = np.hypot(d.fork_x - d.snout_x, d.fork_y - d.snout_y)
    r = (d.length_cm / px) / d.cm_per_px                      # new scale / old (shared) scale
    m = (d.is_rgb == 1) & np.isfinite(r) & (r > 0)
    print(f"[rgb scale] {int(m.sum())} RGB photos. per-photo scale / shared scale: median {r[m].median():.3f}, "
          f"spread (sd/mean) {r[m].std() / r[m].mean():.1%}, 5th-95th percentile {r[m].quantile(.05):.2f}-{r[m].quantile(.95):.2f}")
    print("            (the spread is how far the shared-scale proxy was off for the average photo)")
    for c in ["length_fork_cm", "max_width_cm", "dorsal_width_cm"]:
        d.loc[m, c] = d.loc[m, c] * r[m]
    for c in ["area_cm2", "body_area_cm2"]:
        d.loc[m, c] = d.loc[m, c] * r[m] ** 2
    d = d[(d.is_rgb == 0) | m]
    return d


def fit_predict(train, test, cols, variant, k_offset=None):
    """Fit on `train`, predict `test` (RGB-D rows). Returns predicted weight (g)."""
    rgbd = train[train.is_rgb == 0]
    if variant == "rgbd_only":
        tr = rgbd
    elif variant == "rgb_only":
        tr = train[train.is_rgb == 1]
    else:
        tr = train
    if len(tr) < 10:
        return None
    tr, te = tr.copy(), test.copy()
    if len(rgbd) >= 5:
        lr = LinearRegression().fit(rgbd[["length_fork_cm"]], rgbd.length_cm)
        est = lambda d: lr.predict(d[["length_fork_cm"]])
    else:
        est = lambda d: d.length_fork_cm.values          # no RGB-D calibration available: RGB-D scale already in cm
    tr["length_cm_est"] = np.where(tr.is_rgb == 1, tr.length_cm, est(tr))      # RGB training photos: exact length
    te["length_cm_est"] = est(te)
    ind = variant == "plus_rgb_ind"

    def X(d):
        x = np.log(d[cols].astype(float).clip(lower=1e-6)).values
        return np.column_stack([x, d.is_rgb.values]) if ind else x

    y = np.log(tr.weight_g.values)
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 2, 30))).fit(X(tr), y)
    smear = float(np.mean(np.exp(y - m.predict(X(tr)))))
    return np.exp(m.predict(X(te))) * smear


def repeated_cv(rgbd, rgb_dev, cols, variant, seeds, k=5):
    out = np.full((len(seeds), len(rgbd)), np.nan)
    for si, s in enumerate(seeds):
        order = np.random.RandomState(s).permutation(len(rgbd))
        for f in np.array_split(order, k):
            va = rgbd.iloc[f]
            tr = pd.concat([rgbd.drop(rgbd.index[f]), rgb_dev])
            p = fit_predict(tr, va, cols, variant)
            if p is not None:
                out[si, f] = np.abs(p / va.weight_g.values - 1)
    return out


def loso(rgbd, rgb_dev, cols, variant, ks=(0, 5, 10), draws=10):
    rng = np.random.RandomState(0)
    sess = rgbd.session.astype(str)
    names = [s for s, n in sess.value_counts().items() if n >= 12]
    if len(names) < 2:
        return None
    res = {k: [] for k in ks}
    for s in names:
        te, tr = rgbd[sess == s], pd.concat([rgbd[sess != s], rgb_dev])
        p = fit_predict(tr, te, cols, variant)
        if p is None:
            continue
        y = te.weight_g.values
        lr_ = np.log(y / p)
        for k in ks:
            if k == 0:
                res[0].append(np.abs(p / y - 1))
                continue
            for _ in range(draws):
                i = rng.permutation(len(te))
                cal, rest = i[:k], i[k:]
                res[k].append(np.abs(p[rest] * np.exp(np.median(lr_[cal])) / y[rest] - 1))
    return {k: 100 * np.mean(np.concatenate(v)) for k, v in res.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--features", required=True, help="results_final/features_gt_v2_belt_mode.csv (from weight_model.py)")
    ap.add_argument("--out", default="results_final")
    ap.add_argument("--repeats", type=int, default=20)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)

    d = load(a)
    rgbd = d[d.is_rgb == 0]
    rgb_dev = d[(d.is_rgb == 1) & (d.split == "dev")]
    print(f"\nRGB-D fish: {len(rgbd)} (sessions {rgbd.session.value_counts().to_dict()}); RGB dev photos used for training: {len(rgb_dev)}")
    seeds = list(range(a.repeats))

    rows = []
    cv_err = {}
    for sname, cols in SETS.items():
        for v in VARIANTS:
            e = repeated_cv(rgbd, rgb_dev, cols, v, seeds)
            cv_err[(sname, v)] = e
            per_seed = 100 * np.nanmean(e, axis=1)
            row = dict(model=sname, variant=v, cv_MAPE=per_seed.mean(), cv_seed_sd=per_seed.std())
            base = cv_err.get((sname, "rgbd_only"))
            if base is not None:
                row["vs_rgbd_only"] = 100 * np.nanmean(e - base)           # paired: same fish, same splits
            lo = loso(rgbd, rgb_dev, cols, v)
            if lo:
                for k, val in lo.items():
                    row[f"LOSO_k{k}"] = val
            dev_rgbd = rgbd[rgbd.split == "dev"]
            te = rgbd[rgbd.split == "test"]
            if len(te):
                p = fit_predict(pd.concat([dev_rgbd, rgb_dev]), te, cols, v)
                row["test_MAPE"] = 100 * np.mean(np.abs(p / te.weight_g.values - 1)) if p is not None else np.nan
            rows.append(row)
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\nMAPE % on RGB-D fish. cv = repeated 5-fold; vs_rgbd_only = paired difference to the baseline (negative = better); "
          "LOSO_k = train on RGB photos + one RGB-D session, test the other, k weighed fish used to fix the offset; "
          f"test = held-out test fish (n={int((rgbd.split == 'test').sum())}):")
    print(res.round(2).to_string(index=False))
    res.to_csv(Path(a.out) / "rgb_scale_experiment.csv", index=False)

    b2 = res[res.model == "M3"].set_index("variant")
    best = b2.loc[["plus_rgb", "plus_rgb_ind"]].cv_MAPE.idxmin()
    gain = b2.loc["rgbd_only", "cv_MAPE"] - b2.loc[best, "cv_MAPE"]
    lo_ok = all(b2.loc[best, c] <= b2.loc["rgbd_only", c] + 0.3 for c in ["LOSO_k0", "LOSO_k5"] if c in b2.columns)
    print("\nVERDICT (model M3)")
    print(f"  baseline (RGB-D only) CV {b2.loc['rgbd_only', 'cv_MAPE']:.2f}%;  best RGB-augmented variant: {best} CV {b2.loc[best, 'cv_MAPE']:.2f}%  "
          f"(gain {gain:+.2f} points)")
    if gain >= 0.3 and lo_ok:
        print("  The RGB photos help and the new-session test does not get worse: worth adopting (retrain stage 3 with them).")
    elif gain >= 0.3:
        print("  Helps within the sessions but not on the new-session test: the RGB fish differ systematically from the RGB-D fish. "
              "Not safe to adopt.")
    else:
        print("  Gain under 0.3 points: the RGB photos add nothing the RGB-D fish do not already give. Keep the current model.")


if __name__ == "__main__":
    main()
