"""
FINAL hold-out evaluation. Run this ONCE, after every modelling choice is settled.

  python final_test.py --manifest manifest_prepared.csv --root ./ --features results_final/features_gt_v2_belt_mode.csv \
      --conf ~/Downloads/SN15044540.conf --ckpt runs/rgb_final/last.pt --out results_final_test --confirm

Stage 1: the network trained on ALL 286 dev fish (train.py --fold -1, RGB only). It has never seen a test-split fish.
Stage 2: calibration + M / M2 / M3 weight models fitted on ALL dev RGB-D fish (hand labels, depth/fx scale) + the 200 RGB dev photos.
Scored on the 20 RGB-D fish of the test split, on PREDICTIONS only (predicted mask + keypoints; scale = median depth under the predicted
mask / factory fx). The hand-label version of the same fish is printed as a reference. The 53 RGB test photos cannot be scored for
weight (no depth scale). Reports MAPE, MAE (g, cm), bias, and a 95% bootstrap interval over fish.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression

from blind_session_rgb_test import SETS, rescale
from blind_session_test import fish_depth_cm
from features import extract_features
from fish_data import build_model, read_depth_mm, read_rgb, resolve
from intrinsics_check import read_fx
from rgb_perphoto_scale_test import fit_predict, load
from show_prediction import predict

FEATS = ["length_fork_cm", "area_cm2", "max_width_cm", "dorsal_width_cm"]


def boot(err, n=2000, seed=0):
    rng = np.random.RandomState(seed)
    m = [rng.choice(err, len(err)).mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--features", required=True)
    ap.add_argument("--conf", required=True)
    ap.add_argument("--ckpt", required=True, help="RGB-only network trained on all dev fish (--fold -1)")
    ap.add_argument("--out", default="results_final_test")
    ap.add_argument("--confirm", action="store_true", help="required: acknowledges this evaluates the held-out test split")
    a = ap.parse_args()
    if not a.confirm:
        raise SystemExit("This scores the held-out test split. Run it once, when everything else is final; add --confirm to proceed.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    fx_by_w = {w: fx for _, (w, fx) in read_fx(a.conf).items()}
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    assert not ck["use_depth"], "use the RGB-only network"
    net = build_model(False, ck["encoder"], pretrained=False).to(device)
    net.load_state_dict(ck["state"]); net.eval()

    d = load(a)
    rgbd = d[d.is_rgb == 0].copy()
    rgbd["session"] = rgbd.session.astype(str)
    rgb_dev = d[(d.is_rgb == 1) & (d.split == "dev")].copy()
    print("depth at every RGB-D fish (hand-drawn masks; training features and the hand-label reference only) ...")
    rgbd["z_cm"] = [fish_depth_cm(r, a.root) for r in rgbd.itertuples()]
    rgbd = rgbd[rgbd.z_cm.notna()].copy()
    gt = rescale(rgbd, rgbd.z_cm / pd.Series([fx_by_w[int(w)] for w in rgbd.img_w], index=rgbd.index))
    train = pd.concat([gt[gt.split == "dev"], rgb_dev])
    te_gt = gt[gt.split == "test"]
    print(f"Stage 2 trained on {int((train.is_rgb == 0).sum())} dev RGB-D fish + {int((train.is_rgb == 1).sum())} RGB dev photos; "
          f"scoring {len(te_gt)} test-split RGB-D fish")

    rows = []
    for r in te_gt.itertuples():
        rgb = read_rgb(resolve(a.root, r.rgb_path))
        res = predict(net, rgb, ck["img_size"], device)
        ih, iw = rgb.shape[:2]
        dep = read_depth_mm(resolve(a.root, r.depth_path), (ih, iw))
        v = dep[(res["seg"] > 0) & (dep > 0)]
        f = extract_features(res["seg"], res["kp"], float(np.median(v)) / 10.0 / fx_by_w[int(r.img_w)]) if v.size >= 500 else {}
        rows.append({"image_id": r.image_id, **{k: f.get(k, np.nan) for k in FEATS}})
    pr = pd.DataFrame(rows).set_index("image_id")
    pr = pr.join(te_gt[["weight_g", "length_cm", "session"]])
    pr["is_rgb"] = 0.0
    ok = pr[FEATS].notna().all(axis=1)
    print(f"{int((~ok).sum())} test fish dropped (no usable depth/keypoints in the prediction)")
    pr = pr[ok]

    lr = LinearRegression().fit(train[train.is_rgb == 0][["length_fork_cm"]], train[train.is_rgb == 0].length_cm)
    res_rows, perfish = [], pr[["session", "weight_g", "length_cm"]].copy()
    for src, te in (("network predictions", pr), ("hand labels (reference)", te_gt.loc[pr.index])):
        le = lr.predict(te[["length_fork_cm"]]) - te.length_cm.values
        lp = np.abs(le / te.length_cm.values) * 100
        for name, cols in SETS.items():
            p = fit_predict(train, te, cols, "plus_rgb")
            e = p / te.weight_g.values - 1
            lo, hi = boot(np.abs(e) * 100)
            res_rows.append(dict(inputs=src, model=name, n=len(te), weight_mape_pct=100 * np.abs(e).mean(), weight_ci_lo=lo, weight_ci_hi=hi,
                                 weight_mae_g=np.abs(p - te.weight_g.values).mean(), weight_bias_pct=100 * e.mean(),
                                 length_mape_pct=lp.mean(), length_ci_lo=boot(lp)[0], length_ci_hi=boot(lp)[1],
                                 length_mae_cm=np.abs(le).mean(), length_bias_cm=le.mean()))
            if src == "network predictions":
                perfish[f"weight_pred_{name}_g"] = p
        if src == "network predictions":
            perfish["length_pred_cm"] = lr.predict(te[["length_fork_cm"]])
    r = pd.DataFrame(res_rows)
    r.to_csv(out / "final_test_summary.csv", index=False)
    perfish.to_csv(out / "final_test_fish.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\nFINAL HOLD-OUT (test-split RGB-D fish, predictions only)")
    print(r.round(2).to_string(index=False))
    print(f"\nwrote {out / 'final_test_summary.csv'} and final_test_fish.csv")


if __name__ == "__main__":
    main()
