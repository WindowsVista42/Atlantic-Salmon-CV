"""
Chart of the three training/testing situations for the blind-scale case (scale = depth / factory fx, nothing from the test fish).

  python scenario_compare.py --manifest manifest_prepared.csv --root ./ --features results_final/features_gt_v2_belt_mode.csv --conf ~/Downloads/SN15044540.conf --out results_final

  1. Oct session RGB-D fish + the RGB dev photos  -> tested on every Dec fish   (new session)
  2. Dec session RGB-D fish + the RGB dev photos  -> tested on every Oct fish   (new session)
  3. Both sessions mixed: repeated 5-fold over the 106 RGB-D fish; each fold's training part (about 85 RGB-D fish from BOTH sessions)
     + the RGB dev photos, tested on the held-out RGB-D fish of both sessions (familiar sessions)
Models M, M2, M3, all trained with the RGB photos added.  Writes scenario_compare.csv and scenario_compare.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from blind_session_rgb_test import SETS, rescale
from blind_session_test import fish_depth_cm
from intrinsics_check import read_fx
from rgb_perphoto_scale_test import fit_predict, load

COL = {"M": "#257de0", "M2": "#f47230", "M3": "#2b2b2b"}
MARK = {"M": "o", "M2": "s", "M3": "D"}


def lenerr(tr, te):
    lr = LinearRegression().fit(tr[["length_fork_cm"]], tr.length_cm)
    return 100 * np.mean(np.abs(lr.predict(te[["length_fork_cm"]]) / te.length_cm.values - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--features", required=True)
    ap.add_argument("--conf", required=True)
    ap.add_argument("--out", default="results_final")
    ap.add_argument("--repeats", type=int, default=10)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    d = load(a)
    fx_by_w = {w: fx for _, (w, fx) in read_fx(a.conf).items()}
    rgbd = d[d.is_rgb == 0].copy()
    rgb_dev = d[(d.is_rgb == 1) & (d.split == "dev")].copy()
    rgbd["session"] = rgbd.session.astype(str)
    print("measuring the depth at every RGB-D fish ...")
    rgbd["z_cm"] = [fish_depth_cm(r, a.root) for r in rgbd.itertuples()]
    rgbd = rgbd[rgbd.z_cm.notna()].copy()
    rgbd = rescale(rgbd, rgbd.z_cm / pd.Series([fx_by_w[int(w)] for w in rgbd.img_w], index=rgbd.index))   # depth / fx scale for every RGB-D fish
    ss = sorted(rgbd.session.unique())
    n = rgbd.session.value_counts().to_dict()

    rows = []
    for tr_s, te_s in ((ss[0], ss[1]), (ss[1], ss[0])):
        tr, te = rgbd[rgbd.session == tr_s], rgbd[rgbd.session == te_s]
        lab = f"{n[tr_s]} {tr_s[5:10]} RGB-D + {len(rgb_dev)} RGB photos\n-> tested on {n[te_s]} {te_s[5:10]} fish (new session)"
        for m, cols in SETS.items():
            p = fit_predict(pd.concat([tr, rgb_dev]), te, cols, "plus_rgb")
            rows.append(dict(scenario=lab, model=m, weight_mape=100 * np.mean(np.abs(p / te.weight_g.values - 1)), length_mape=lenerr(tr, te), n_test=len(te)))
    errs = {m: [] for m in SETS}
    lerrs = []
    for s in range(a.repeats):
        order = np.random.RandomState(s).permutation(len(rgbd))
        for f in np.array_split(order, 5):
            te, tr = rgbd.iloc[f], rgbd.drop(rgbd.index[f])
            lerrs.append(lenerr(tr, te))
            for m, cols in SETS.items():
                p = fit_predict(pd.concat([tr, rgb_dev]), te, cols, "plus_rgb")
                errs[m].append(np.abs(p / te.weight_g.values - 1))
    ntr = int(round(len(rgbd) * 0.8))
    lab3 = f"~{ntr} RGB-D (both sessions) + {len(rgb_dev)} RGB photos\n-> tested on ~{len(rgbd) - ntr} held-out RGB-D fish (familiar sessions)"
    for m in SETS:
        rows.append(dict(scenario=lab3, model=m, weight_mape=100 * np.mean(np.concatenate(errs[m])), length_mape=np.mean(lerrs), n_test=len(rgbd)))
    r = pd.DataFrame(rows)
    r["test"] = r.scenario.map({sc: f"Test {k + 1}" for k, sc in enumerate(dict.fromkeys(r.scenario))})
    r.to_csv(out / "scenario_compare.csv", index=False)
    print(r.round(2).to_string(index=False))
    plot(r, out)
    print(f"wrote {out / 'scenario_compare_weight.png'} and {out / 'scenario_compare_length.png'}")


def plot(r, out_dir):
    """r: columns test, model (M, M2, M3), weight_mape, length_mape. Writes two separate charts."""
    out_dir = Path(out_dir)
    plot_one(r, "weight_mape", "Weight error (average % off)", out_dir / "scenario_compare_weight.png")
    plot_one(r, "length_mape", "Length error (average % off)", out_dir / "scenario_compare_length.png")


def plot_one(r, key, ttl, path):
    tests = list(dict.fromkeys(r.test))
    models = list(dict.fromkeys(r.model))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for i, t in enumerate(tests):
        for j, m in enumerate(models):
            v = r[(r.test == t) & (r.model == m)][key].iloc[0]
            y = i + (j - 1) * 0.2
            ax.scatter(v, y, s=70, marker=MARK[m], color=COL[m], edgecolor="white", linewidth=1.2, zorder=3, label=m if i == 0 else None)
            ax.text(v + 0.03 * r[key].max(), y, f"{v:.1f}%", va="center", fontsize=9, color="#444")
    ax.set_xlim(0, r[key].max() * 1.2)
    ax.set_title(ttl, fontsize=11.5, loc="left")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(left=False)
    ax.set_xlabel("average absolute error, %", fontsize=10)
    ax.set_yticks(range(len(tests)))
    ax.set_yticklabels(tests, fontsize=11)
    ax.invert_yaxis()
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
