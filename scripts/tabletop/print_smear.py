"""
Print the Duan smearing factor (and the ridge alpha and coefficients) of the fitted weight models.

  python print_smear.py --manifest manifest_prepared.csv --features results_final/features_gt_v2_belt_mode.csv
"""
import argparse

import numpy as np
import pandas as pd

from fish_data import load_manifest
from weight_model import SETS, add_length_est, fit_weight

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--features", required=True)
a = ap.parse_args()

df = load_manifest(a.manifest).set_index("image_id", drop=False)
if "label_ok" in df.columns:
    df = df[df.label_ok != 0]
gt = pd.read_csv(a.features, index_col="image_id")
d = df.drop(columns=[c for c in gt.columns if c in df.columns]).join(gt)
d = d[(d.dataset == "rgbd") & d.length_fork_cm.notna() & d.weight_g.notna()].copy()
add_length_est(d, d)

for name in ("M", "M2", "M3"):
    key = next((k for k in SETS if k.split("_")[0] == name), None)
    if key is None:
        continue
    cols = SETS[key]
    t = d[d[cols].notna().all(axis=1)]
    m, smear = fit_weight(t, cols)
    ridge = m.named_steps["ridgecv"]
    print(f"{name}  n={len(t)}  smearing factor = {smear:.5f}  ({100 * (smear - 1):+.2f}% on every prediction)  ridge alpha = {ridge.alpha_:.4g}")
    print("     standardized coefficients:", ", ".join(f"{c}={b:+.3f}" for c, b in zip(cols, ridge.coef_)))
