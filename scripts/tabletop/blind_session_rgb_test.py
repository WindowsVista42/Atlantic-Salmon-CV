"""
Blind-batch test WITH the RGB photos added to the weight-model training.

  python blind_session_rgb_test.py --manifest manifest_prepared.csv --root ./ --features results_final/features_gt_v2_belt_mode.csv --conf ~/Downloads/SN15044540.conf --out results_final

Same test as blind_session_test.py / intrinsics_check.py: train on one RGB-D session, test on the other, nothing from the test session
(no hand length, no weight, no scale). The test session's scale is depth / factory fx (fx by image width, from the camera .conf).
New here: the training set can also contain the dev RGB photos, each with its own exact scale (hand length / snout-fork pixels, the same
trick as rgb_perphoto_scale_test.py; training photos only).

Training variants   rgbd_only (one RGB-D session)   plus_rgb (that session + RGB dev photos)   rgb_only (RGB dev photos; the RGB-D session only gives the length calibration)
Models              M (length, area), M2 (+max height), M3 (+dorsal height)
Test scale          depth: median in-mask depth / factory fx for training RGB-D rows and test rows  (the blind case)
                    own:   each session's own constant scale (reference only; not available blind)
Writes blind_session_rgb_test.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from blind_session_test import fish_depth_cm, lenstats
from intrinsics_check import read_fx
from rgb_perphoto_scale_test import fit_predict, load

SETS = {"M": ["length_cm_est", "area_cm2"],
        "M2": ["length_cm_est", "area_cm2", "max_width_cm"],
        "M3": ["length_cm_est", "area_cm2", "max_width_cm", "dorsal_width_cm"]}
VARIANTS = ["rgbd_only", "plus_rgb", "rgb_only"]


def rescale(d, scale_cm_per_px):
    r = (scale_cm_per_px / d.cm_per_px).values
    d = d.copy()
    for c in ("length_fork_cm", "max_width_cm", "dorsal_width_cm"):
        d[c] = d[c].values * r
    for c in ("area_cm2", "body_area_cm2"):
        d[c] = d[c].values * r ** 2
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--features", required=True)
    ap.add_argument("--conf", required=True)
    ap.add_argument("--out", default="results_final")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = load(a)                                             # RGB photos already carry their per-photo scale
    fx_by_w = {w: fx for _, (w, fx) in read_fx(a.conf).items()}
    rgbd = d[d.is_rgb == 0].copy()
    rgb_dev = d[(d.is_rgb == 1) & (d.split == "dev")].copy()
    rgbd["session"] = rgbd.session.astype(str)
    print("measuring the depth at every RGB-D fish ...")
    rgbd["z_cm"] = [fish_depth_cm(r, a.root) for r in rgbd.itertuples()]
    rgbd = rgbd[rgbd.z_cm.notna()].copy()
    rgbd["fx"] = [fx_by_w[int(w)] for w in rgbd.img_w]
    rgbd["depth_scale"] = rgbd.z_cm / rgbd.fx
    ss = sorted(rgbd.session.unique())
    print(f"RGB-D fish {len(rgbd)} {rgbd.session.value_counts().to_dict()}; RGB dev photos for training {len(rgb_dev)}")

    rows = []
    for tr_s, te_s in ((ss[0], ss[1]), (ss[1], ss[0])):
        for scale_mode in ("depth", "own"):
            tr0, te0 = rgbd[rgbd.session == tr_s], rgbd[rgbd.session == te_s]
            if scale_mode == "depth":
                tr_r, te_r = rescale(tr0, tr0.depth_scale), rescale(te0, te0.depth_scale)
            else:
                tr_r, te_r = tr0, te0
            # length: calibration on the training RGB-D session (the RGB photos do not change it)
            from sklearn.linear_model import LinearRegression
            lr = LinearRegression().fit(tr_r[["length_fork_cm"]], tr_r.length_cm)
            ls = lenstats(lr.predict(te_r[["length_fork_cm"]]), te_r.length_cm.values)
            for mname, cols in SETS.items():
                for v in VARIANTS:
                    train = pd.concat([tr_r, rgb_dev]) if v != "rgbd_only" else tr_r
                    p = fit_predict(train, te_r, cols, v)
                    if p is None:
                        continue
                    e = p / te_r.weight_g.values - 1
                    rows.append(dict(direction=f"{tr_s[:10]} -> {te_s[:10]}", test_scale=scale_mode, model=mname, variant=v, n_test=len(te_r),
                                     weight_mape_pct=100 * np.mean(np.abs(e)), weight_bias_pct=100 * np.mean(e),
                                     length_mape_pct=ls["length_mape_pct"], length_mae_cm=ls["length_mae_cm"]))
    r = pd.DataFrame(rows)
    r.to_csv(out / "blind_session_rgb_test.csv", index=False)
    pd.set_option("display.width", 250)
    for sm, title in (("depth", "BLIND: scale = depth / factory fx (test session)"), ("own", "REFERENCE: each session's own constant scale (not available blind)")):
        t = r[r.test_scale == sm]
        print(f"\n{title}\nweight MAPE % on the unseen session (no weigh-ins)")
        print(t.pivot_table(index=["model", "variant"], columns="direction", values="weight_mape_pct").assign(
            average=lambda x: x.mean(axis=1)).round(2).to_string())
        print(f"length MAPE % (same for every model): " + ", ".join(
            f"{k}: {v:.2f}% ({t[t.direction == k].length_mae_cm.iloc[0]:.2f} cm)" for k, v in t.groupby('direction').length_mape_pct.first().items()))
    b = r[(r.test_scale == "depth")].groupby(["model", "variant"]).weight_mape_pct.mean().sort_values()
    print(f"\nBEST blind (depth scale, averaged over both directions): {b.index[0][0]} / {b.index[0][1]}  {b.iloc[0]:.2f}%")
    print(f"wrote {out / 'blind_session_rgb_test.csv'}")


if __name__ == "__main__":
    main()
