"""Accuracy of the tabletop length (and weight) estimates, from a CSV.

    uv run --no-sync python scripts/tabletop_analysis.py results.csv             # real data
    uv run --no-sync python scripts/tabletop_analysis.py --mock                  # writes and analyzes made-up data (to test the script)

CSV columns (header row required; extra columns are ignored):
    fish_id, true_length_cm, est_length_cm            required
    true_weight_g, est_weight_g                       optional

Writes <out>/tabletop_results.json, tabletop_table.md and fig_tabletop.png (default out: outputs/paper).
The mock data is random numbers. Nothing from it should be reported.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def summarize(true, est, boot=4000, seed=0):
    true, est = np.asarray(true, float), np.asarray(est, float)
    err = est - true
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(err), (boot, len(err)))
    mae = np.abs(err).mean()
    sd = err.std(ddof=1)
    return dict(n=len(err), bias=float(err.mean()), mae=float(mae), mae_ci95=[float(np.quantile(np.abs(err)[idx].mean(1), q)) for q in (0.025, 0.975)],
                mape_pct=float((np.abs(err) / true).mean() * 100), rmse=float(np.sqrt((err ** 2).mean())), sd=float(sd),
                loa95=[float(err.mean() - 1.96 * sd), float(err.mean() + 1.96 * sd)], r=float(np.corrcoef(true, est)[0, 1]),
                within_5pct=float((np.abs(err) / true <= 0.05).mean() * 100), within_10pct=float((np.abs(err) / true <= 0.10).mean() * 100))


def make_mock(path: Path, n=40, seed=0):
    rng = np.random.default_rng(seed)
    L = rng.normal(57, 5, n)
    W = 0.0095 * L ** 3.0 * rng.normal(1, 0.05, n)
    pd.DataFrame(dict(fish_id=np.arange(n), true_length_cm=L.round(1), est_length_cm=(L + rng.normal(0.2, 1.2, n)).round(1),
                      true_weight_g=W.round(0), est_weight_g=(W * rng.normal(1.0, 0.07, n)).round(0))).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "paper"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.mock:
        path = out / "tabletop_MOCK.csv"
        make_mock(path)
    elif a.csv:
        path = Path(a.csv)
    else:
        ap.error("give a CSV or --mock")
    df = pd.read_csv(path)
    need = {"fish_id", "true_length_cm", "est_length_cm"}
    if not need <= set(df.columns):
        raise SystemExit(f"missing columns: {sorted(need - set(df.columns))}")
    pairs = {"length (cm)": ("true_length_cm", "est_length_cm")}
    if {"true_weight_g", "est_weight_g"} <= set(df.columns):
        pairs["weight (g)"] = ("true_weight_g", "est_weight_g")
    res = {"source": str(path), "mock": bool(a.mock)}
    fig, ax = plt.subplots(2, len(pairs), figsize=(3.9 * len(pairs), 6.2), squeeze=False)
    lines = ["| quantity | n | bias | MAE (95% CI) | MAPE % | RMSE | within 5% | within 10% | r |", "|---|---|---|---|---|---|---|---|---|"]
    for c, (name, (tcol, ecol)) in enumerate(pairs.items()):
        d = df[[tcol, ecol]].dropna()
        s = summarize(d[tcol], d[ecol])
        res[name] = s
        lines.append(f"| {name} | {s['n']} | {s['bias']:+.2f} | {s['mae']:.2f} ({s['mae_ci95'][0]:.2f}-{s['mae_ci95'][1]:.2f}) | {s['mape_pct']:.1f} | {s['rmse']:.2f} | {s['within_5pct']:.0f}% | {s['within_10pct']:.0f}% | {s['r']:.3f} |")
        t, e = d[tcol].to_numpy(), d[ecol].to_numpy()
        lo, hi = min(t.min(), e.min()), max(t.max(), e.max())
        ax[0, c].scatter(t, e, s=12, color="#0072B2", alpha=0.8, linewidths=0)
        ax[0, c].plot([lo, hi], [lo, hi], color="#555555", lw=0.8)
        ax[0, c].set_xlabel(f"measured {name}"); ax[0, c].set_ylabel(f"estimated {name}"); ax[0, c].set_title(f"r = {s['r']:.2f}, MAE {s['mae']:.2f}")
        m, diff = (t + e) / 2, e - t
        ax[1, c].scatter(m, diff, s=12, color="#0072B2", alpha=0.8, linewidths=0)
        for y, ls in ((s["bias"], "-"), (s["loa95"][0], "--"), (s["loa95"][1], "--")):
            ax[1, c].axhline(y, color="#555555", lw=0.8, ls=ls)
        ax[1, c].set_xlabel(f"mean of measured and estimated {name}"); ax[1, c].set_ylabel("estimate - measured")
    if a.mock:
        fig.suptitle("MOCK DATA, not results", color="#D55E00")
    fig.tight_layout()
    fig.savefig(out / ("fig_tabletop_MOCK.png" if a.mock else "fig_tabletop.png"))
    tag = "_MOCK" if a.mock else ""
    (out / f"tabletop_table{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / f"tabletop_results{tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
