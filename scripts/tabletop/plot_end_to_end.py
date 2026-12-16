"""
Side-by-side horizontal bar chart of the end-to-end results (weight MAPE per model, length MAPE per test).

  python plot_end_to_end.py --csv results_final/end_to_end_scenarios.csv --out results_final/end_to_end_mape.png
  python plot_end_to_end.py ... --inputs "hand labels (reference)"      # the same chart for the hand-label rows
  python plot_end_to_end.py ... --final_csv results_final_test/final_test_summary.csv   # adds a "Final test" row (M3 only) at the bottom

MAPE = mean over held-out fish of |predicted - actual| / actual * 100. Length is the same for M, M2 and M3, so it is one bar per test.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL = {"M": "#257de0", "M2": "#f47230", "M3": "#2b2b2b"}
LEN = "#878787"
FINAL = "#6a4ce2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="results_final/end_to_end_mape.png")
    ap.add_argument("--inputs", default="network predictions")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--final_csv", default=None, help="final_test_summary.csv: adds a bottom row with the M3 final hold-out result")
    a = ap.parse_args()
    r = pd.read_csv(a.csv)
    r = r[r.inputs == a.inputs]
    tests = list(dict.fromkeys(r.test))
    fin = None
    if a.final_csv:
        f = pd.read_csv(a.final_csv)
        f = f[(f.inputs == a.inputs) & (f.model == "M3")].iloc[0]
        fin = (float(f.weight_mape_pct), float(f.length_mape_pct), int(f.n))
    models = [m for m in COL if m in set(r.model)]
    plt.rcParams.update({"font.size": 13})
    fig, (aw, al) = plt.subplots(1, 2, figsize=(11, 5.2 + (1.0 if a.final_csv else 0)), gridspec_kw={"width_ratios": [1.15, 1]}, sharey=True)
    bh, gap = 0.22, 0.0
    for i, t in enumerate(tests):
        for j, m in enumerate(models):
            v = r[(r.test == t) & (r.model == m)].weight_mape.iloc[0]
            y = i + (j - (len(models) - 1) / 2) * (bh + 0.03)
            aw.barh(y, v, height=bh, color=COL[m], label=m, zorder=3)
            aw.text(v + 0.012 * r.weight_mape.max(), y, f"{v:.1f}%", va="center", fontsize=12, color="#333")
        v = r[r.test == t].length_mape.iloc[0]
        al.barh(i, v, height=0.34, color=LEN, label="Length (all models)", zorder=3)
        al.text(v + 0.012 * r.length_mape.max() * 3, i, f"{v:.1f}%", va="center", fontsize=12, color="#333")
    if fin:
        i = len(tests)
        aw.barh(i, fin[0], height=bh, color=FINAL, zorder=3)
        aw.text(fin[0] + 0.012 * r.weight_mape.max(), i, f"{fin[0]:.1f}%", va="center", fontsize=12, color="#333")
        al.barh(i, fin[1], height=0.34, color=FINAL, zorder=3)
        al.text(fin[1] + 0.012 * r.length_mape.max() * 3, i, f"{fin[1]:.1f}%", va="center", fontsize=12, color="#333")
        aw.axhline(i - 0.5, color="#dddddd", lw=0.8, ls=(0, (4, 3)), zorder=1)
        al.axhline(i - 0.5, color="#dddddd", lw=0.8, ls=(0, (4, 3)), zorder=1)
    for ax, ttl, mx in ((aw, "Weight MAPE (%)", r.weight_mape.max()), (al, "Length MAPE (%)", r.length_mape.max())):
        ax.set_title(ttl, loc="left", fontsize=14.5)
        ax.set_xlim(0, mx * 1.22)
        ax.set_xlabel("MAPE, %", fontsize=13)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#bbbbbb")
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    rows = tests + (["Final test"] if fin else [])
    aw.set_yticks(range(len(rows)))
    aw.set_yticklabels(rows, fontsize=14)
    aw.invert_yaxis()
    h = [plt.Rectangle((0, 0), 1, 1, color=COL[m]) for m in models] + [plt.Rectangle((0, 0), 1, 1, color=LEN)]
    lab = models + ["Length (all models)"]
    if fin:
        h.append(plt.Rectangle((0, 0), 1, 1, color=FINAL))
        lab.append(f"M3 final hold-out (n={fin[2]})")
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(a.out, dpi=a.dpi)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
