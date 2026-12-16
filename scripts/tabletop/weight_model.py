"""
Stage 2: turn mask + keypoints (+ height map) into length (cm) and weight (g).

  python weight_model.py --manifest manifest_prepared.csv --root DATA --out results \
         --preds preds/rgb_test/predictions.csv            # optional: predicted masks/keypoints for the test fish

What it does
  1. Builds features from GROUND-TRUTH masks/keypoints for all rows (cached in results/features_gt.csv).
  2. Calibrates fork length (px -> cm) against your measured length_cm  (linear: a*x + b).
  3. Fits ridge regressions  log(weight) ~ log(features)  for several feature sets and reports
       - 5-fold grouped CV on the dev fish (GT features)
       - the held-out test fish with GT features   (upper bound)
       - the held-out test fish with PREDICTED features from the network   (what you'd actually get)
  4. Sanity-checks the depth-derived dimensions against your measured thickness_cm / height_cm.
  5. Saves final models (fit on all dev fish) to results/models.joblib.
"""
import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import extract_features
from fish_data import depth_scale_of, has_depth, height_map_cm, load_manifest, read_depth_mm, read_mask, resolve

SETS = {
    "A_length":            ["length_cm_est"],
    "M2_length+silhouette":["length_cm_est", "area_cm2", "max_width_cm"],
    "M3_+dorsal_width":    ["length_cm_est", "area_cm2", "max_width_cm", "dorsal_width_cm"],   # M, M2, M3 are the three models in the report
    "B3_body+dorsal":      ["length_cm_est", "body_area_cm2", "dorsal_width_cm"],
    "M_length+area":       ["length_cm_est", "area_cm2"],
    "C_rgbd":              ["length_cm_est", "area_cm2", "max_width_cm", "volume_cm3", "p95_h_cm"],
    "D_LxWxT":             ["length_cm_est", "dorsal_width_cm", "dorsal_h_cm"],      # weight ~ L x height x thickness
}
DEPTH_FEATS = {"volume_cm3", "p95_h_cm", "dorsal_h_cm", "max_h_cm", "mean_h_cm"}
ORACLE = ["length_cm", "thickness_cm", "height_cm"]     # measured by hand; NOT available at inference time


# ------------------------------------------------------------------ features
def build_feature_table(df, root, pred=None):
    """pred=None -> ground-truth masks/keypoints. pred=DataFrame -> predicted ones (rows matched on image_id)."""
    rows = []
    for r in df.itertuples():
        if pred is None:
            mask = read_mask(resolve(root, r.mask_path))
            kps = [(r.snout_x, r.snout_y), (r.fork_x, r.fork_y)]
            iw, ih = getattr(r, "img_w", np.nan), getattr(r, "img_h", np.nan)
            if np.isfinite(iw) and np.isfinite(ih) and mask.shape != (int(ih), int(iw)):   # keypoints are in RGB pixels
                mask = cv2.resize(mask, (int(iw), int(ih)), interpolation=cv2.INTER_NEAREST)
        else:
            p = pred.loc[r.image_id]
            mask = read_mask(p.pred_mask_path)
            kps = [(p.pred_snout_x, p.pred_snout_y), (p.pred_fork_x, p.pred_fork_y)]
        hmap = None
        if has_depth(r._asdict()):
            d = read_depth_mm(resolve(root, r.depth_path), mask.shape)
            hmap = height_map_cm(d) * depth_scale_of(r)
        f = extract_features(mask, kps, r.cm_per_px, hmap)
        rows.append(dict(image_id=r.image_id, **f))
    return pd.DataFrame(rows).set_index("image_id")


# ------------------------------------------------------------------- modelling
def add_length_est(train, test):
    """Calibrate snout-fork length to measured length on `train`; apply to train and test."""
    lr = LinearRegression().fit(train[["length_fork_cm"]], train["length_cm"])
    for d in (train, test):
        d["length_cm_est"] = lr.predict(d[["length_fork_cm"]])
    return lr


def _X(d, cols):
    return np.log(d[cols].astype(float).clip(lower=1e-6)).values


def fit_weight(train, cols):
    y = np.log(train["weight_g"].values)
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 2, 30))).fit(_X(train, cols), y)
    smear = float(np.mean(np.exp(y - m.predict(_X(train, cols)))))   # Duan smearing: log-space bias correction
    return m, smear


def predict_weight(m, smear, d, cols):
    return np.exp(m.predict(_X(d, cols))) * smear


def loso_with_calibration(data, sets, ks=(0, 5, 10, 20), min_n=12, draws=10):
    """Leave-one-SESSION-out: train on all other sessions, predict the held-out one, optionally correcting the session's
    weight offset from k weighed fish of that session (median log-ratio). This is the deployment question: how good is the
    model on a NEW session, and how many weigh-ins per session does it take to fix the offset?"""
    rng = np.random.RandomState(0)
    sess = data.session.astype(str)
    big = [x for x, n in sess.value_counts().items() if n >= min_n]
    if len(big) < 2:
        return None
    out = []
    for name, cols in sets.items():
        res = {k: [] for k in ks}
        bias = []
        for sname in big:
            te = data[sess == sname].copy()
            tr = data[sess != sname].copy()
            add_length_est(tr, te)
            tr = tr[tr[cols].notna().all(axis=1)]
            te = te[te[cols].notna().all(axis=1)]
            if len(tr) < 15 or len(te) < min_n:
                continue
            m, sm = fit_weight(tr, cols)
            p = predict_weight(m, sm, te, cols)
            y = te.weight_g.values
            lr_ = np.log(y / p)
            bias.append(np.mean(p / y - 1))
            for k in ks:
                if k == 0:
                    res[0].append(np.abs(p / y - 1))
                    continue
                if len(te) - k < 5:
                    continue
                for _ in range(draws):
                    i = rng.permutation(len(te))
                    cal, rest = i[:k], i[k:]
                    off = np.median(lr_[cal])
                    res[k].append(np.abs(p[rest] * np.exp(off) / y[rest] - 1))
        row = dict(model=name, mean_session_bias_pct=100 * np.mean(bias) if bias else np.nan)
        for k in ks:
            row[f"MAPE_k{k}"] = 100 * np.mean(np.concatenate(res[k])) if res[k] else np.nan
        out.append(row)
    return pd.DataFrame(out)


def metrics(y, p):
    e = p - y
    return dict(n=len(y), MAE_g=np.mean(np.abs(e)), MAPE_pct=100 * np.mean(np.abs(e) / y), RMSE_g=np.sqrt(np.mean(e ** 2)),
                bias_g=np.mean(e), R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="results")
    ap.add_argument("--min_ruler", type=int, default=25, help="evaluate the 'rgb_ruler' subset when the dev split has at least this many "
                    "RGB photos with a ruler scale (small numbers give noisy results)")
    ap.add_argument("--fit_all", action="store_true", help="ALSO fit the final models on dev + test fish and save them as "
                    "models_all.joblib (use these for deployment once you are happy with the evaluation; models.joblib stays dev-only so "
                    "the numbers above remain honest)")
    ap.add_argument("--preds", default=None, help="predictions.csv from predict.py (test fish)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_manifest(a.manifest).set_index("image_id", drop=False)
    if "label_ok" in df.columns:      # rows whose weight/length label is implausible: fine for the network, not for this stage
        n_bad = int((df.label_ok == 0).sum())
        if n_bad:
            print(f"[labels] excluding {n_bad} rows with label_ok == 0 from the weight stage (they stay in network training)")
        df = df[df.label_ok != 0]
    FEATURE_VERSION = "v2_belt_mode"                          # bump when the feature code changes
    gt_path = out / f"features_gt_{FEATURE_VERSION}.csv"
    gt = pd.read_csv(gt_path, index_col="image_id") if gt_path.exists() else None
    if gt is not None and not df.index.isin(gt.index).all():
        gt = None                                             # cached features are stale (manifest changed)
    if gt is None:
        gt = build_feature_table(df, a.root)
        gt.to_csv(gt_path)
    data = df.join(gt, rsuffix="_f")
    dev, test = data[data.split == "dev"].copy(), data[data.split == "test"].copy()

    pred_feats = None
    if a.preds:
        pr = pd.read_csv(a.preds).set_index("image_id")
        pdf = df.loc[df.index.intersection(pr.index)]
        pred_feats = build_feature_table(pdf, a.root, pr)
        pred_feats = pdf.join(pred_feats, rsuffix="_f")
        pr_kp = pr.loc[pdf.index]
        e = np.hypot(pr_kp.pred_snout_x - pdf.snout_x, pr_kp.pred_snout_y - pdf.snout_y), \
            np.hypot(pr_kp.pred_fork_x - pdf.fork_x, pr_kp.pred_fork_y - pdf.fork_y)
        print(f"\nKeypoint error on predicted rows (px):  snout {e[0].mean():.2f}   fork {e[1].mean():.2f}   "
              f"(cm: {(e[0] * pdf.cm_per_px).mean():.3f} / {(e[1] * pdf.cm_per_px).mean():.3f})")

    results = []

    def record(subset, name, kind, y, p):
        results.append(dict(subset=subset, model=name, eval=kind, **metrics(y, p)))

    def pick(d, subset):
        if subset == "depth_only":
            return d[d.depth_path.str.len() > 0]
        if subset == "rgb_ruler":
            return d[(d.dataset == "rgb") & (d.get("scale_source", "") == "ruler")]
        return d

    subsets = ["all", "depth_only"]
    if "scale_source" in dev.columns and int(((dev.dataset == "rgb") & (dev.scale_source == "ruler")).sum()) >= a.min_ruler:
        subsets.append("rgb_ruler")           # RGB photos whose scale comes from a ruler in the photo (no label-fitted scale)
    for subset in subsets:
        sd, st = pick(dev, subset), pick(test, subset)
        sp = None if pred_feats is None else pick(pred_feats, subset)
        sets = {k: v for k, v in SETS.items() if subset == "depth_only" or not (set(v) & DEPTH_FEATS)}
        if len(sd) < 15:
            continue

        # ---- 5-fold grouped CV on dev (uses the folds from prepare_manifest.py)
        for name, cols in {**sets, "oracle_measured": ORACLE}.items():
            if name == "oracle_measured" and (subset == "all" or sd[["thickness_cm", "height_cm"]].isna().any().any()):
                continue
            oof = pd.Series(index=sd.index, dtype=float)
            for k in sorted(sd.fold.unique()):
                tr, va = sd[sd.fold != k].copy(), sd[sd.fold == k].copy()
                add_length_est(tr, va)
                ok_tr = tr[cols].notna().all(axis=1)
                m, sm = fit_weight(tr[ok_tr], cols)
                ok_va = va[cols].notna().all(axis=1)
                oof[va.index[ok_va]] = predict_weight(m, sm, va[ok_va], cols)
            ok = oof.notna()
            record(subset, name, "cv_dev_GT", sd.weight_g[ok].values, oof[ok].values)

        # ---- NEW-SESSION check: leave one session out, with k weighed fish used to correct that session's offset
        allr = pd.concat([sd, st]) if len(st) else sd
        lo = loso_with_calibration(allr, sets)
        if lo is not None:
            print(f"\n[{subset}] leave-one-SESSION-out (MAPE % on the held-out session; k = weighed fish from that session "
                  f"used to correct its weight offset; k=0 is a brand-new session with no weigh-ins):")
            print(lo.round(2).to_string(index=False))

        # ---- final fit on all dev, evaluate on test
        if len(st):
            tr, te = sd.copy(), st.copy()
            lr = add_length_est(tr, te)
            for name, cols in sets.items():
                m, sm = fit_weight(tr[tr[cols].notna().all(axis=1)], cols)
                ok = te[cols].notna().all(axis=1)
                if ok.any():
                    record(subset, name, "test_GT", te.weight_g[ok].values, predict_weight(m, sm, te[ok], cols))
                if sp is not None:
                    tp = sp[sp.index.isin(te.index)].copy()
                    tp["length_cm_est"] = lr.predict(tp[["length_fork_cm"]])
                    okp = tp[cols].notna().all(axis=1)
                    if okp.any():
                        record(subset, name, "test_PRED", tp.weight_g[okp].values, predict_weight(m, sm, tp[okp], cols))
            if sp is not None:
                tp = sp[sp.index.isin(te.index)].copy()
                tp["length_cm_est"] = lr.predict(tp[["length_fork_cm"]])
                el = tp.length_cm_est - tp.length_cm
                print(f"[{subset}] LENGTH on test from predicted keypoints: MAE {el.abs().mean():.2f} cm, "
                      f"MAPE {100 * (el.abs() / tp.length_cm).mean():.2f}%, bias {el.mean():+.2f} cm  (n={len(tp)})")

    res = pd.DataFrame(results)
    pd.set_option("display.width", 200)
    print("\n" + res.round(2).to_string(index=False))
    res.to_csv(out / "weight_results.csv", index=False)

    # ---- sanity check: do depth/silhouette dimensions correspond to your hand measurements?
    dd = data[(data.depth_path.str.len() > 0) & data.thickness_cm.notna() & data.height_cm.notna()]
    if len(dd) >= 10:
        print("\nDimension check on depth fish (feature vs hand measurement). Use this to see which camera-derived "
              "dimension matches which measurement (depends on whether fish lie on their side or belly-down).")
        chk = []
        for f in ["max_width_cm", "dorsal_width_cm", "p95_h_cm", "dorsal_h_cm", "max_h_cm"]:
            for tgt in ["thickness_cm", "height_cm"]:
                ok = dd[f].notna()
                chk.append(dict(feature=f, vs=tgt, pearson_r=np.corrcoef(dd[f][ok], dd[tgt][ok])[0, 1],
                                median_ratio=float(np.median(dd[f][ok] / dd[tgt][ok])), n=int(ok.sum())))
        print(pd.DataFrame(chk).round(3).to_string(index=False))
        # per session: is the depth feature good everywhere, or only in one batch / camera setup?
        rows = []
        for sess, g in dd.groupby("session"):
            ok = g.dorsal_h_cm.notna()
            if ok.sum() > 5:
                rows.append(dict(session=sess, n=int(ok.sum()),
                                 r_dorsal_h_vs_thickness=np.corrcoef(g.dorsal_h_cm[ok], g.thickness_cm[ok])[0, 1],
                                 median_ratio=float(np.median(g.dorsal_h_cm[ok] / g.thickness_cm[ok])),
                                 suggested_depth_scale=float(1.0 / np.median(g.dorsal_h_cm[ok] / g.thickness_cm[ok])),
                                 r_dorsal_width_vs_height=np.corrcoef(g.dorsal_width_cm[ok], g.height_cm[ok])[0, 1]))
        print("\nBy session:\n" + pd.DataFrame(rows).round(3).to_string(index=False))
        print("(suggested_depth_scale makes the camera height equal your hand thickness for that session. It is only "
              "meaningful if the ratios DIFFER between sessions; apply with prepare_manifest.py --depth_scale SESSION=VALUE)")
        w = dd.assign(ratio=dd.dorsal_h_cm / dd.thickness_cm)
        w = w.reindex((np.log(w.ratio)).abs().sort_values(ascending=False).index).head(10)
        print("\nLargest disagreements, camera dorsal height vs hand thickness (look at these depth maps first):")
        print(w[["session", "length_cm", "thickness_cm", "dorsal_h_cm", "ratio"]].round(2).to_string())

    # ---- final models on all dev data
    models = {}
    for subset, sd in [("all", dev), ("depth_only", dev[dev.depth_path.str.len() > 0])]:
        tr = sd.copy()
        if len(tr) < 15:
            continue
        lr = add_length_est(tr, tr.copy())
        for name, cols in SETS.items():
            if subset == "all" and set(cols) & DEPTH_FEATS:
                continue
            m, sm = fit_weight(tr[tr[cols].notna().all(axis=1)], cols)
            models[f"{subset}/{name}"] = dict(cols=cols, model=m, smear=sm, length_calib=lr)
    joblib.dump(models, out / "models.joblib")
    print(f"\nsaved {len(models)} models -> {out / 'models.joblib'}")
    if a.fit_all:
        models_all = {}
        for subset, sd in [("all", data), ("depth_only", data[data.depth_path.str.len() > 0])]:
            tr = sd.copy()
            if len(tr) < 15:
                continue
            lr = add_length_est(tr, tr.copy())
            for name, cols in SETS.items():
                if subset == "all" and set(cols) & DEPTH_FEATS:
                    continue
                m, sm = fit_weight(tr[tr[cols].notna().all(axis=1)], cols)
                models_all[f"{subset}/{name}"] = dict(cols=cols, model=m, smear=sm, length_calib=lr)
        joblib.dump(models_all, out / "models_all.joblib")
        print(f"saved {len(models_all)} models fit on ALL {len(data)} fish -> {out / 'models_all.joblib'} (for measure.py)")


if __name__ == "__main__":
    main()
