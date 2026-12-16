"""
Do the ZED Mini factory intrinsics explain the focal mismatch between the two table sessions?  No tape measure needed.

  python intrinsics_check.py --manifest manifest_prepared.csv --root ./ --features results_final/features_gt_v2_belt_mode.csv --conf SN15044540.conf

1. Reads LEFT_CAM_HD (1280 wide) and LEFT_CAM_FHD (1920 wide) fx from the factory .conf; session -> mode by image width.
2. For every fish, implied camera->fish distance  Z_true = fx x (hand length / snout-fork length in px)   (hand length gives the true cm per pixel).
3. Compares it with the depth map's median in-mask depth:  gap = Z_true - z_depth, per session, in cm, in % of depth and in units of hand thickness.
     gap ~ constant cm across fish      -> additive depth offset (e.g. the depth reads the top of the fish, the length is at mid-body)
     gap ~ constant % of depth          -> multiplicative depth scale (RAFT/resize problem)
4. Blind test (train on one session, test on the other) with the factory fx and the offset or scale learned on the TRAINING session only.
Writes intrinsics_check.csv.
"""
import argparse
import configparser
from pathlib import Path

import numpy as np
import pandas as pd

from blind_session_test import MODELS, fish_depth_cm, lenstats
from fish_data import load_manifest
from weight_model import SETS, add_length_est, fit_weight, predict_weight


def read_fx(conf):
    if not Path(conf).is_file():
        raise FileNotFoundError(f"--conf: no file at '{conf}' (give the full path to the SN15044540.conf, e.g. ~/Downloads/SN15044540.conf)")
    cp = configparser.ConfigParser()
    cp.read(conf)
    missing = [k for k in ("LEFT_CAM_HD", "LEFT_CAM_FHD", "LEFT_CAM_2K") if k not in cp]
    if missing:
        raise KeyError(f"{conf} has sections {list(cp.sections())[:8]}, missing {missing}; use the factory .conf with the LEFT_CAM_* sections")
    return {"HD": (1280, float(cp["LEFT_CAM_HD"]["fx"])), "FHD": (1920, float(cp["LEFT_CAM_FHD"]["fx"])),
            "2K": (2208, float(cp["LEFT_CAM_2K"]["fx"]))}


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
    fxs = read_fx(a.conf)
    by_w = {w: (m, fx) for m, (w, fx) in fxs.items()}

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
    d["mode"] = [by_w.get(int(w), ("?", np.nan))[0] for w in d.img_w]
    d["fx"] = [by_w.get(int(w), ("?", np.nan))[1] for w in d.img_w]
    assert d.fx.notna().all(), f"image widths {sorted(d.img_w.unique())} do not match 1280/1920/2208"
    px_len = d.length_fork_cm / d.cm_per_px
    d["z_true"] = d.fx * d.length_cm / px_len          # camera->fish distance implied by the hand length
    d["gap_cm"] = d.z_true - d.z_cm
    d["gap_pct"] = 100 * d.gap_cm / d.z_cm
    d["ratio_depth_over_true"] = d.z_cm / d.z_true
    ss = sorted(d.session.unique())

    print("\nPER SESSION: factory fx, implied true distance vs the depth map")
    rows = []
    for s in ss:
        g = d[d.session == s]
        r = dict(session=s, mode=g["mode"].iloc[0], fx=g.fx.iloc[0], n=len(g), z_depth_cm=g.z_cm.median(), z_true_cm=g.z_true.median(),
                 gap_cm_median=g.gap_cm.median(), gap_cm_sd=g.gap_cm.std(), gap_pct_median=g.gap_pct.median(), gap_pct_sd=g.gap_pct.std(),
                 corr_gap_vs_depth=np.corrcoef(g.gap_cm, g.z_cm)[0, 1])
        if "thickness_cm" in g.columns and g.thickness_cm.notna().any():
            r["half_thickness_cm"] = g.thickness_cm.median() / 2
        rows.append(r)
    pr = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(pr.round(2).to_string(index=False))
    print("\nReading it: a gap close to half the fish thickness means the depth map reads the top of the fish while the length is measured at "
          "mid-body (additive, same in cm in both sessions). A gap that is the same % in both sessions means a multiplicative depth error. "
          "Gap in cm similar in both sessions + small sd => correct with an additive offset.")

    res = []
    for tr_s, te_s in ((ss[0], ss[1]), (ss[1], ss[0])):
        tr, te = d[d.session == tr_s].copy(), d[d.session == te_s].copy()
        off, mul = tr.gap_cm.median(), tr.z_true.div(tr.z_cm).median()
        variants = {"factory fx, raw depth": lambda z: z,
                    f"factory fx, depth + {off:.1f} cm (offset from training session)": lambda z: z + off,
                    f"factory fx, depth x {mul:.3f} (scale from training session)": lambda z: z * mul}
        for lab, fn in variants.items():
            t = te.copy()
            ratio = (fn(t.z_cm) / t.fx) / t.cm_per_px
            for c in ("length_fork_cm", "max_width_cm", "dorsal_width_cm"):
                t[c] = te[c].values * ratio.values
            for c in ("area_cm2", "body_area_cm2"):
                t[c] = te[c].values * ratio.values ** 2
            trc = tr.copy()
            trc_ratio = (fn(trc.z_cm) / trc.fx) / trc.cm_per_px
            for c in ("length_fork_cm", "max_width_cm", "dorsal_width_cm"):
                trc[c] = tr[c].values * trc_ratio.values
            for c in ("area_cm2", "body_area_cm2"):
                trc[c] = tr[c].values * trc_ratio.values ** 2
            add_length_est(trc, t)
            row = dict(direction=f"{tr_s[:10]} -> {te_s[:10]}", scale=lab, n=len(t), **lenstats(t.length_cm_est.values, t.length_cm.values))
            for m in MODELS:
                cols = SETS[m]
                mdl, sm = fit_weight(trc[trc[cols].notna().all(axis=1)], cols)
                p = predict_weight(mdl, sm, t, cols)
                row[f"weight_{m.split('_')[0]}_mape_pct"] = 100 * np.mean(np.abs(p / t.weight_g.values - 1))
            res.append(row)
    r = pd.DataFrame(res)
    print("\nBLIND TEST with the factory intrinsics (unseen session, no weigh-ins, no test-session scale)")
    print(r[["direction", "scale", "length_mape_pct", "length_mae_cm", "within_1cm_pct", "weight_M_mape_pct", "weight_M2_mape_pct", "weight_M3_mape_pct"]]
          .round(2).to_string(index=False))
    pr.to_csv(out / "intrinsics_check_sessions.csv", index=False)
    r.to_csv(out / "intrinsics_check.csv", index=False)
    print(f"\nwrote {out / 'intrinsics_check.csv'} and intrinsics_check_sessions.csv")


if __name__ == "__main__":
    main()
