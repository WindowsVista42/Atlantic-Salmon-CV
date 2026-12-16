"""KS distances between every pair of length distributions (tabletop truth, annotated train / held-out, model predictions) and the
correlations that go with them -> outputs/paper/dist_matrix_*.{csv,md}, fig_dist_matrix.png, correlations.md

    uv run --no-sync python scripts/dist_matrix.py [--tabletop path/to/data.csv]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_analysis as pa

ap = argparse.ArgumentParser()
ap.add_argument("--tabletop", default=r"C:/Users/abc/.claude/uploads/9459d5a8-f0c5-4c60-94fa-703622f2dd97/2ed68c32-data.csv")
a = ap.parse_args()
out = ROOT / "outputs" / "paper"
tt = pd.read_csv(a.tabletop)
tt_kept = tt[tt.exclusion_reason.isna()]
fish = pd.read_csv(out / "data_fish.csv")
fish = fish[fish.split.isin(["train", "held-out"])]
ev = pd.read_csv(out / "eval_fish.csv")
hit = ev[ev.hit.astype(bool)]

def groups(kind):
    g = {"tabletop": tt.length_cm.to_numpy(float)}
    if len(tt_kept) != len(tt):
        g["tabletop, no euthanized"] = tt_kept.length_cm.to_numpy(float)
    g.update({"annotated train": fish[fish.split == "train"][f"{kind}_mm"].to_numpy() / 10,
         "annotated held-out": fish[fish.split == "held-out"][f"{kind}_mm"].to_numpy() / 10})
    for m, short in [("ImageNet start", "ImageNet pred."), ("autoencoder start", "autoenc. pred.")]:
        g[f"{short} (held-out)"] = hit[hit.model == m][f"pred_{kind}"].to_numpy() / 10
    return g

md = []
fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
for ax, (kind, title) in zip(axs, [("path", "path length"), ("fork", "fork length")]):
    g = groups(kind)
    names = list(g)
    D = pd.DataFrame(index=names, columns=names, dtype=float)
    P = D.copy()
    for i in names:
        for j in names:
            D.loc[i, j], P.loc[i, j] = pa.ks_2samp(g[i], g[j]) if i != j else (0.0, 1.0)
    D.to_csv(out / f"dist_matrix_{kind}_D.csv"); P.to_csv(out / f"dist_matrix_{kind}_p.csv")
    n = {k: len(v) for k, v in g.items()}
    md += [f"### KS D between {title} distributions (cm)", "", "| | n | mean (cm) | " + " | ".join(names) + " |", "|---|---|---|" + "---|" * len(names)]
    for i in names:
        md.append(f"| {i} | {n[i]} | {g[i].mean():.1f} | " + " | ".join("-" if i == j else f"{D.loc[i, j]:.2f}" + ("*" if P.loc[i, j] < 0.05 else "") for j in names) + " |")
    md += ["", "`*` = asymptotic p < 0.05 (optimistic: fish in neighbouring frames are not independent).", ""]
    im = ax.imshow(D.to_numpy(), cmap="Blues", vmin=0, vmax=0.5)
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    ax.set_xticklabels([f"{k}\n(n={n[k]})" for k in names], rotation=40, ha="right", fontsize=7); ax.set_yticklabels(names, fontsize=7)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, f"{D.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if D.iloc[i, j] > 0.3 else "black")
    ax.set_title(f"KS D, {title}", fontsize=10); ax.grid(False)
fig.colorbar(im, ax=axs, shrink=0.8, label="KS D")
plt.savefig(out / "fig_dist_matrix.png", dpi=150, bbox_inches="tight")

# correlations
rows = []
def add(name, x, y):
    rho, p, n = pa.spearman(x, y)
    rows.append((name, n, pa.pearson(x, y), rho, p))
add("tabletop: length vs weight", tt.length_cm, tt.weight_g)
if len(tt_kept) != len(tt):
    add("tabletop (no euthanized): length vs weight", tt_kept.length_cm, tt_kept.weight_g)
add("annotated fish: fork vs path length", fish.fork_mm, fish.path_mm)
add("annotated fish: path length vs depth", fish.path_mm, fish.depth_mm)
for m in ("ImageNet start", "autoencoder start"):
    h = hit[hit.model == m]
    add(f"{m}: predicted vs annotated path length (matched, held-out)", h.pred_path, h.gt_path)
    add(f"{m}: predicted vs annotated fork length (matched, held-out)", h.pred_fork, h.gt_fork)
    add(f"{m}: predicted vs annotated depth (matched, held-out)", h.pred_depth, h.gt_depth)
md += ["### Correlations", "", "| pair | n | Pearson r | Spearman rho | permutation p |", "|---|---|---|---|---|"]
md += [f"| {n} | {k} | {r:.2f} | {rho:.2f} | {pa.fmt_p(p)} |" for n, k, r, rho, p in rows]
(out / "dist_matrix.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
