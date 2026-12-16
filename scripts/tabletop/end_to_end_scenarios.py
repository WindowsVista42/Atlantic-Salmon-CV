"""
The three scenario tests (same fish as scenario_compare.py) run END TO END: the held-out fish go through the network and everything
after it on PREDICTED values only. Training (network and weight model) uses hand labels; no held-out fish is ever seen by the
network or the weight model, and no hand length, weight or scale of a held-out fish is used.

Networks needed (RGB-only, `--fold -1`, no validation). Train them first; 'SESSION' is the session name in the manifest:
  # Test 1 (train Oct, test Dec) needs a network that never saw any Dec RGB-D fish; Test 2 the mirror image
  python train.py --manifest manifest_prepared.csv --root ./ --out runs/rgb_hold_2026-12-04_rgbd --fold -1 --epochs 120 --exclude_sessions 2026-12-04_rgbd
  python train.py --manifest manifest_prepared.csv --root ./ --out runs/rgb_hold_2026-10-23_rgbd --fold -1 --epochs 120 --exclude_sessions 2026-10-23_rgbd
  # Test 3: the five fold networks (each never saw its fold's fish)
  for k in 0 1 2 3 4; do python train.py --manifest manifest_prepared.csv --root ./ --out runs/rgb_f$k --fold $k; done   # best.pt

  python end_to_end_scenarios.py --manifest manifest_prepared.csv --root ./ --features results_final/features_gt_v2_belt_mode.csv \
      --conf SN15044540.conf --hold_ckpt "runs/rgb_hold_{session}/last.pt" --fold_ckpt "runs/rgb_f{fold}/best.pt" --out results_final

Test 1 / 2: Stage 2 on the other session's DEV RGB-D fish (the same fish Stage 1 saw) + RGB dev photos; scored on every fish of the
held-out session (or only its dev fish with --score_dev_only, which leaves the test-split fish untouched everywhere).
Test 3: the manifest's 5 folds over the 86 dev RGB-D fish. Fold k: Stage 2 on the dev RGB-D fish of the other folds + RGB dev photos of
the other folds; scored on fold k's RGB-D fish, with fold k's network. (The earlier Test 3 used random repeated splits of ~21 fish;
a network cannot be retrained per repeat, so this uses the fixed folds that the networks were trained on.)
Scale = median depth inside the PREDICTED mask / factory fx. Models M, M2, M3.
Writes end_to_end_scenarios.csv (predicted values, and hand labels for the same fish as a reference), end_to_end_scenarios_fish.csv, and the two charts.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from blind_session_rgb_test import SETS, rescale
from blind_session_test import fish_depth_cm
from features import extract_features
from fish_data import build_model, read_depth_mm, read_rgb, resolve
from intrinsics_check import read_fx
from rgb_perphoto_scale_test import fit_predict, load
from scenario_compare import lenerr, plot
from show_prediction import predict

FEATS = ["length_fork_cm", "area_cm2", "max_width_cm", "dorsal_width_cm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--features", required=True)
    ap.add_argument("--conf", required=True)
    ap.add_argument("--hold_ckpt", required=True, help='pattern with {session}, e.g. "runs/rgb_hold_{session}/last.pt"')
    ap.add_argument("--fold_ckpt", required=True, help='pattern with {fold}, e.g. "runs/rgb_f{fold}/best.pt"')
    ap.add_argument("--out", default="results_final")
    ap.add_argument("--score_dev_only", action="store_true",
                    help="Tests 1/2: score only the dev fish of the held-out session (leaves the test-split fish completely untouched)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    fx_by_w = {w: fx for _, (w, fx) in read_fx(a.conf).items()}
    _d = load(a)
    _sess = sorted(_d[_d.is_rgb == 0].session.astype(str).unique())
    _folds = sorted(int(f) for f in _d[(_d.is_rgb == 0) & (_d.split == "dev")].fold.unique() if int(f) >= 0)
    need = [(a.hold_ckpt.format(session=s_), f"python train.py --manifest {a.manifest} --root {a.root} --out {Path(a.hold_ckpt.format(session=s_)).parent} "
             f"--fold -1 --epochs 120 --exclude_sessions {s_}") for s_ in _sess]
    need += [(a.fold_ckpt.format(fold=f), f"python train.py --manifest {a.manifest} --root {a.root} --out {Path(a.fold_ckpt.format(fold=f)).parent} --fold {f}") for f in _folds]
    miss = [(p, c) for p, c in need if not Path(p).is_file()]
    if miss:
        print("These networks have not been trained yet. Train them, then re-run:\n")
        for p, c in miss:
            print(f"  missing {p}\n    {c}\n")
        raise SystemExit(1)
    nets = {}

    def net(path):
        if path not in nets:
            ck = torch.load(path, map_location=device, weights_only=False)
            assert not ck["use_depth"], "use an RGB-only network"
            m = build_model(False, ck["encoder"], pretrained=False).to(device)
            m.load_state_dict(ck["state"]); m.eval()
            nets[path] = (m, ck["img_size"])
        return nets[path]

    cache = {}

    def predicted_features(r, ckpt):
        key = (r.image_id, ckpt)
        if key not in cache:
            model, size = net(ckpt)
            rgb = read_rgb(resolve(a.root, r.rgb_path))
            res = predict(model, rgb, size, device)
            ih, iw = rgb.shape[:2]
            dep = read_depth_mm(resolve(a.root, r.depth_path), (ih, iw))
            v = dep[(res["seg"] > 0) & (dep > 0)]
            f = {}
            if v.size >= 500:
                f = extract_features(res["seg"], res["kp"], float(np.median(v)) / 10.0 / fx_by_w[int(r.img_w)])
            cache[key] = {k: f.get(k, np.nan) for k in FEATS}
        return cache[key]

    d = load(a)
    rgbd = d[d.is_rgb == 0].copy()
    rgb_dev = d[(d.is_rgb == 1) & (d.split == "dev")].copy()
    rgbd["session"] = rgbd.session.astype(str)
    print("depth at every RGB-D fish (hand-drawn mask; used only to build the TRAINING features) ...")
    rgbd["z_cm"] = [fish_depth_cm(r, a.root) for r in rgbd.itertuples()]
    rgbd = rgbd[rgbd.z_cm.notna()].copy()
    rgbd = rescale(rgbd, rgbd.z_cm / pd.Series([fx_by_w[int(w)] for w in rgbd.img_w], index=rgbd.index))
    ss = sorted(rgbd.session.unique())
    n = rgbd.session.value_counts().to_dict()

    def test_frame(te_rows, ckpt_of):
        """features of the held-out fish from the network's predictions (+ the hand-label version for reference)"""
        rows = []
        for r in te_rows.itertuples():
            rows.append({**predicted_features(r, ckpt_of(r)), "image_id": r.image_id})
        p = pd.DataFrame(rows).set_index("image_id")
        p = p.join(te_rows[["weight_g", "length_cm"]])
        p["is_rgb"] = 0.0
        ok = p[FEATS].notna().all(axis=1)
        return p[ok], int((~ok).sum())

    def score(tr, te_pred, te_gt):
        rec = {}
        for src, te in (("network predictions", te_pred), ("hand labels (reference)", te_gt.loc[te_pred.index])):
            e = {m: np.abs(fit_predict(pd.concat([tr, rgb_tr]), te, cols, "plus_rgb") / te.weight_g.values - 1) for m, cols in SETS.items()}
            rec[src] = (e, np.abs(lenerr_vec(tr, te)))
        return rec

    def lenerr_vec(tr, te):
        from sklearn.linear_model import LinearRegression
        lr = LinearRegression().fit(tr[["length_fork_cm"]], tr.length_cm)
        return lr.predict(te[["length_fork_cm"]]) / te.length_cm.values - 1

    rows, perfish = [], []

    def add(test, label, parts):
        """parts: list of (errs dict, len_errs, ids) accumulated over folds/directions"""
        for src in ("network predictions", "hand labels (reference)"):
            for m in SETS:
                w = np.concatenate([p[src][0][m] for p in parts])
                rows.append(dict(test=test, scenario=label, inputs=src, model=m, weight_mape=100 * w.mean(),
                                 length_mape=100 * np.concatenate([p[src][1] for p in parts]).mean(), n_test=len(w)))

    for k, (tr_s, te_s) in enumerate(((ss[0], ss[1]), (ss[1], ss[0])), start=1):
        tr = rgbd[(rgbd.session == tr_s) & (rgbd.split == "dev")]          # Stage 2 sees the same fish as Stage 1: dev only
        te_gt = rgbd[rgbd.session == te_s]
        if a.score_dev_only:
            te_gt = te_gt[te_gt.split == "dev"]
        rgb_tr = rgb_dev
        ck = a.hold_ckpt.format(session=te_s)
        te_pred, dropped = test_frame(te_gt, lambda r, ck=ck: ck)
        print(f"Test {k}: {len(te_pred)} fish scored ({dropped} dropped: no usable depth/keypoints in the prediction)")
        rec = score(tr, te_pred, te_gt)
        add(f"Test {k}", f"{len(tr)} {tr_s[5:10]} dev RGB-D + {len(rgb_tr)} RGB photos -> {len(te_gt)} {te_s[5:10]} fish (new session), network blind", [rec])
        perfish.append(te_pred.assign(test=f"Test {k}"))

    dev = rgbd[rgbd.split == "dev"]
    parts = []
    for f in sorted(dev.fold.unique()):
        if int(f) < 0:
            continue
        te_gt = dev[dev.fold == f]
        tr = dev[dev.fold != f]
        rgb_tr = rgb_dev[rgb_dev.fold != f]
        ck = a.fold_ckpt.format(fold=int(f))
        te_pred, dropped = test_frame(te_gt, lambda r, ck=ck: ck)
        parts.append(score(tr, te_pred, te_gt))
        perfish.append(te_pred.assign(test="Test 3"))
        print(f"Test 3 fold {int(f)}: {len(te_pred)} fish scored ({dropped} dropped)")
    add("Test 3", f"5 folds over {len(dev)} dev RGB-D fish (both sessions) + RGB photos -> out-of-fold fish, network blind", parts)

    r = pd.DataFrame(rows)
    r.to_csv(out / "end_to_end_scenarios.csv", index=False)
    pd.concat(perfish).to_csv(out / "end_to_end_scenarios_fish.csv")
    pd.set_option("display.width", 250)
    print(r.drop(columns="scenario").round(2).to_string(index=False))
    tmp = out / "_tmp_plot"
    tmp.mkdir(exist_ok=True)
    plot(r[r.inputs == "network predictions"], tmp)           # drawn in a temp folder so the earlier charts are not overwritten
    for f in ("weight", "length"):
        (tmp / f"scenario_compare_{f}.png").replace(out / f"end_to_end_scenarios_{f}.png")
    tmp.rmdir()
    print(f"wrote {out / 'end_to_end_scenarios.csv'}, end_to_end_scenarios_weight.png and end_to_end_scenarios_length.png")
    print("(the hand-label rows are the same fish scored with hand masks/keypoints, so the gap is the cost of Stage 1)")


if __name__ == "__main__":
    main()
