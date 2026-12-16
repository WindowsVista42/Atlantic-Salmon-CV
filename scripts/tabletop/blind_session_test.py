"""
The blind-batch test: how accurate are LENGTH and WEIGHT on a whole session the model has never seen, with no weighed fish and no hand-fitted scale?

  python blind_session_test.py --manifest manifest_prepared.csv --root ./ --features results_final/features_gt_v2_belt_mode.csv --out results_final

For each direction (train on one session, test on the other), using ONLY information from the training session:
  scale     per-fish cm per pixel = (median depth over the fish) / focal, where focal = the training session's focal length (median of depth / session scale)
            multiplied by the image-width ratio (1920/1280 = 1.5) for the other camera resolution. The test session's hand lengths are never used.
  length    snout-fork length x that scale, then the linear calibration to hand length fitted on the training session.
  weight    models M, M2 and M3 fitted on the training session (features in its own scale), applied to the test fish with the depth-based scale. No offset.
Reference rows show what you get when the test session's own scale is used (the optimistic numbers in earlier tables).
Uses the true keypoints and masks (features file), so the network's keypoint error is not included (add about 0.5 cm for it).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from fish_data import load_manifest, read_depth_mm, read_mask, resolve
from weight_model import SETS, add_length_est, fit_weight, predict_weight

MODELS = ["M_length+area", "M2_length+silhouette", "M3_+dorsal_width"]


def fish_depth_cm(r, root):
    m = read_mask(resolve(root, r.mask_path))
    iw, ih = int(r.img_w), int(r.img_h)
    if m.shape != (ih, iw):
        m = cv2.resize(m, (iw, ih), interpolation=cv2.INTER_NEAREST)
    d = read_depth_mm(resolve(root, r.depth_path), (ih, iw))
    v = d[(m > 0) & (d > 0)]
    return float(np.median(v)) / 10.0 if v.size >= 500 else np.nan


def lenstats(est, true):
    e = est - true
    return dict(length_mape_pct=100 * np.mean(np.abs(e / true)), length_mae_cm=np.mean(np.abs(e)), length_bias_cm=np.mean(e),
                within_1cm_pct=100 * np.mean(np.abs(e) <= 1), within_2cm_pct=100 * np.mean(np.abs(e) <= 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", default="results_final")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_manifest(a.manifest).set_index("image_id", drop=False)
    if "label_ok" in df.columns:
        df = df[df.label_ok != 0]
    df = df[(df.dataset == "rgbd") & (df.depth_path.fillna("").astype(str).str.len() > 0)]
    gt = pd.read_csv(a.features, index_col="image_id")
    d = df.drop(columns=[c for c in gt.columns if c in df.columns]).join(gt)
    d["session"] = d.session.astype(str)
    print("measuring the depth at every fish ...")
    d["z_cm"] = [fish_depth_cm(r, a.root) for r in d.itertuples()]
    need = ["length_fork_cm", "area_cm2", "max_width_cm", "dorsal_width_cm", "z_cm", "length_cm", "weight_g", "cm_per_px"]
    d = d[d[need].notna().all(axis=1)].copy()
    d["focal_own"] = d.z_cm / d.cm_per_px
    ss = sorted(d.session.unique())
    assert len(ss) >= 2, "needs two RGB-D sessions"
    print(f"{len(d)} fish; sessions {d.session.value_counts().to_dict()}; own focal (px): "
          f"{ {s: round(d[d.session == s].focal_own.median(), 1) for s in ss} }")

    rows = []
    for tr_s, te_s in ((ss[0], ss[1]), (ss[1], ss[0])):
        tr, te = d[d.session == tr_s].copy(), d[d.session == te_s].copy()
        f_tr = tr.focal_own.median()
        w_ratio = te.img_w.iloc[0] / tr.img_w.iloc[0]
        f_te_blind = f_tr * w_ratio
        f_te_own = te.focal_own.median()
        print(f"\ntrain {tr_s} -> test {te_s}: focal from training session x width ratio {w_ratio:.2f} = {f_te_blind:.1f} px; "
              f"the test session's own focal is {f_te_own:.1f} px ({100 * (f_te_blind / f_te_own - 1):+.1f}% difference)")
        for label, f_use, per_fish in (("blind: depth scale, focal from training session", f_te_blind, True),
                                       ("reference: depth scale, test session's own focal", f_te_own, True),
                                       ("reference: test session's own constant scale", None, False)):
            t = te.copy()
            s_new = (t.z_cm / f_use) if per_fish else t.cm_per_px
            ratio = s_new / t.cm_per_px
            if per_fish:
                for c in ("length_fork_cm", "max_width_cm", "dorsal_width_cm"):
                    t[c] = te[c].values * ratio.values
                for c in ("area_cm2", "body_area_cm2"):
                    t[c] = te[c].values * ratio.values ** 2
            trc = tr.copy()
            add_length_est(trc, t)                                  # calibration fitted on the TRAINING session only
            row = dict(direction=f"{tr_s[:10]} -> {te_s[:10]}", scale=label, n=len(t), **lenstats(t.length_cm_est.values, t.length_cm.values))
            for m in MODELS:
                cols = SETS[m]
                mdl, sm = fit_weight(trc[trc[cols].notna().all(axis=1)], cols)
                p = predict_weight(mdl, sm, t, cols)
                row[f"weight_{m.split('_')[0]}_mape_pct"] = 100 * np.mean(np.abs(p / t.weight_g.values - 1))
                row[f"weight_{m.split('_')[0]}_bias_pct"] = 100 * np.mean(p / t.weight_g.values - 1)
            rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(out / "blind_session_test.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\nLENGTH on the unseen session")
    print(r[["direction", "scale", "n", "length_mape_pct", "length_mae_cm", "length_bias_cm", "within_1cm_pct", "within_2cm_pct"]].round(2).to_string(index=False))
    print("\nWEIGHT on the unseen session (no weigh-ins; bias: + = predicted too heavy)")
    print(r[["direction", "scale", "weight_M_mape_pct", "weight_M2_mape_pct", "weight_M3_mape_pct",
             "weight_M_bias_pct", "weight_M2_bias_pct", "weight_M3_bias_pct"]].round(2).to_string(index=False))
    b = r[r.scale.str.startswith("blind")]
    print(f"\nBLIND SUMMARY (both directions averaged): length {b.length_mape_pct.mean():.2f}% ({b.length_mae_cm.mean():.2f} cm); "
          f"weight M {b.weight_M_mape_pct.mean():.1f}%, M2 {b.weight_M2_mape_pct.mean():.1f}%, M3 {b.weight_M3_mape_pct.mean():.1f}%")
    print(f"wrote {out / 'blind_session_test.csv'}")


if __name__ == "__main__":
    main()
