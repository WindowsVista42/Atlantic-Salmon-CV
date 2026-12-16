"""Numbers and figures for the experiments section: data, autoencoder, ImageNet start vs autoencoder start (pose, regular model only).

    uv run --no-sync python scripts/paper_analysis.py data      # dataset counts and distributions (no GPU)
    uv run --no-sync python scripts/paper_analysis.py eval      # both pose models on the held-out frames (GPU, a few minutes)
    uv run --no-sync python scripts/paper_analysis.py figs      # figures from the saved results
    uv run --no-sync python scripts/paper_analysis.py all

Everything goes to outputs/paper/ (override with --out). The held-out frames are the ones stored in the pose checkpoints, so the
numbers match the notebook. Ground truth is read from the current labels. No scipy: the KS test and the permutation tests are here.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

POSE = ROOT / "outputs" / "pose_ae"
MODELS = {"ImageNet start": ("pose_imagenet_1f", POSE / "pose_imagenet_1f.pt", "#0072B2"),
          "autoencoder start": ("pose_aeinit_1f", POSE / "pose_aeinit_1f.pt", "#D55E00")}
AE_CKPT = POSE / "rgbd_ae_ae.pt"
AE_RUN = POSE / "ae" / "ae"
BLOCK, THR, GATE = 300, 0.3, 100.0
KP = ["snout tip", "head / gill cover", "front body", "rear body", "caudal peduncle", "tail fork"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130})


# ---- small stats helpers (no scipy) ----------------------------------------------------------------------------------------
def ks_2samp(a, b):
    """Two-sample Kolmogorov-Smirnov: (D, asymptotic p). Samples from the same recording are not independent, so p is optimistic."""
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan")
    allv = np.concatenate([a, b])
    d = float(np.abs(np.searchsorted(a, allv, side="right") / len(a) - np.searchsorted(b, allv, side="right") / len(b)).max())
    en = math.sqrt(len(a) * len(b) / (len(a) + len(b)))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam < 1e-9:
        return d, 1.0
    p = 2 * sum((-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam) for j in range(1, 101))
    return d, float(min(max(p, 0.0), 1.0))


def spearman(x, y, perm=5000, seed=0):
    """(rho, permutation p) on rows where both are finite."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return float("nan"), float("nan"), int(len(x))
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(perm)])
    return rho, float((np.abs(null) >= abs(rho) - 1e-12).mean()), int(len(x))


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else "p < 0.01" if p < 0.01 else f"p = {p:.2f}"


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else float("nan")


def save_json(path, obj):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(obj, indent=1, default=conv), encoding="utf-8")


# ---- context ------------------------------------------------------------------------------------------------------------------
def load_context(use_checkpoint_split=True):
    import torch
    from atlantic_salmon_cv import fishnet_data as fd
    sources = fd.discover_sources(fd.ANNOTATIONS, min_labeled=5, log=lambda *a: None)
    index = {s.key: i for i, s in enumerate(sources)}
    ck = torch.load(MODELS["autoencoder start"][1], map_location="cpu", weights_only=False)["config"]
    samples = set(fd.make_samples(sources, fd.CACHE_ROOT))
    train = [(index[k], i) for k, i in ck["train"]["train"] if (index.get(k), i) in samples]
    val = [(index[k], i) for k, i in ck["train"]["val"] if (index.get(k), i) in samples]
    n_ck = (len(ck["train"]["train"]), len(ck["train"]["val"]))
    return fd, sources, train, val, ck, n_ck


def fish_geometry(P):
    """P (6,3) mm -> fork length (snout to tail fork), path length (along the 6 keypoints), median depth, all in mm."""
    return (float(np.linalg.norm(P[0] - P[-1])), float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), float(np.median(P[:, 2])))


# ---- stage 1: the data --------------------------------------------------------------------------------------------------------
def stage_data(out: Path):
    from atlantic_salmon_cv import rgbd_ae as ae
    fd, sources, train, val, ck, n_ck = load_context()
    rows, fish_rows = [], []
    val_set, tr_set = set(val), set(train)
    for si, s in enumerate(sources):
        for i, F in s.frames.items():
            part = "held-out" if (si, i) in val_set else "train" if (si, i) in tr_set else "uncached"
            for P in F:
                fk, pa, z = fish_geometry(P)
                fish_rows.append(dict(recording=s.recording, frame=i, split=part, fork_mm=fk, path_mm=pa, depth_mm=z, n_in_frame=len(F)))
        sp = lambda part, want: sum(1 for i in (s.labeled if want == "fish" else s.empty) if (si, i) in (val_set if part == "held-out" else tr_set))
        rows.append(dict(recording=s.recording, key=s.key, frames=s.num_frames, fps=s.fps, minutes=(s.num_frames or 0) / s.fps / 60,
                         labeled_frames=len(s.labeled), empty_frames=len(s.empty), fish=sum(len(s.frames[i]) for i in s.labeled),
                         frames_with_2plus=sum(len(s.frames[i]) > 1 for i in s.labeled), partial_dropped=s.partial_fish,
                         train_fish_frames=sp("train", "fish"), train_empty=sp("train", "empty"), held_fish_frames=sp("held-out", "fish"), held_empty=sp("held-out", "empty"),
                         sessions=",".join(s.sessions)))
    per_rec = pd.DataFrame(rows)
    fish = pd.DataFrame(fish_rows)
    fish.to_csv(out / "data_fish.csv", index=False)

    tot = dict(recordings_labeled=len(per_rec), minutes_labeled=float(per_rec.minutes.sum()), frames_labeled_recordings=int(per_rec.frames.sum()),
               labeled_frames=int(per_rec.labeled_frames.sum()), empty_frames=int(per_rec.empty_frames.sum()), annotated_frames=int(per_rec.labeled_frames.sum() + per_rec.empty_frames.sum()),
               fish=int(per_rec.fish.sum()), frames_with_2plus=int(per_rec.frames_with_2plus.sum()), partial_dropped=int(per_rec.partial_dropped.sum()),
               train_samples=len(train), heldout_samples=len(val), checkpoint_split=dict(train=n_ck[0], held_out=n_ck[1]),
               heldout_fish=int((fish.split == "held-out").sum()), train_fish=int((fish.split == "train").sum()),
               heldout_blocks=len({(si, i // BLOCK) for si, i in val}))

    # all recordings (the autoencoder also used the ones without labels)
    ae_cfg = ae_config()
    all_rows = []
    try:
        from atlantic_salmon_cv.zed_io import SvoReader
        for p in sorted(sources[0].svo.parent.glob("*.svo2")):
            r = SvoReader(p, calibration_file=sources[0].calibration, depth_mode="NONE")
            try:
                all_rows.append(dict(recording=p.stem, frames=r.num_frames, fps=float(r.fps), minutes=r.num_frames / float(r.fps) / 60, size=f"{r.width}x{r.height}"))
            finally:
                r.close()
    except Exception as e:  # the SDK may be busy or missing; fall back to what the labels recorded
        print("could not open recordings:", e)
    allrec = pd.DataFrame(all_rows)
    if len(allrec):
        tot.update(recordings_all=len(allrec), minutes_all=float(allrec.minutes.sum()), frames_all=int(allrec.frames.sum()))
        allrec.to_csv(out / "data_recordings_all.csv", index=False)
    tot["autoencoder"] = ae_cfg
    per_rec.to_csv(out / "data_per_recording.csv", index=False)

    # distribution comparisons (KS): is the held-out set like the training set?
    ks = {}
    for col, scale, name in (("fork_mm", 10, "fork length (cm)"), ("path_mm", 10, "path length (cm)"), ("depth_mm", 1000, "depth (m)"), ("n_in_frame", 1, "fish per frame")):
        a, b = fish[fish.split == "train"][col] / scale, fish[fish.split == "held-out"][col] / scale
        d, p = ks_2samp(a, b)
        ks[name] = dict(D=d, p=p, n_train=len(a), n_heldout=len(b), train_mean=float(a.mean()), heldout_mean=float(b.mean()), train_sd=float(a.std()), heldout_sd=float(b.std()))
    recs = sorted(fish.recording.unique())
    if len(recs) == 2:
        for col, scale, name in (("fork_mm", 10, "fork length (cm)"), ("depth_mm", 1000, "depth (m)")):
            d, p = ks_2samp(fish[fish.recording == recs[0]][col] / scale, fish[fish.recording == recs[1]][col] / scale)
            ks[f"{name}, recording 1 vs 2"] = dict(D=d, p=p)
    tot["ks"] = ks
    tot["fish_summary"] = {c: dict(mean=float(fish[c].mean()), sd=float(fish[c].std()), min=float(fish[c].min()), max=float(fish[c].max())) for c in ("fork_mm", "path_mm", "depth_mm")}
    save_json(out / "data_stats.json", tot)

    # figures
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    x = np.arange(len(per_rec))
    ax[0].bar(x - 0.2, per_rec.labeled_frames, 0.4, label="frames with fish", color="#0072B2")
    ax[0].bar(x + 0.2, per_rec.empty_frames, 0.4, label="confirmed empty", color="#999999")
    ax[0].set_xticks(x, [f"rec {i + 1}\n{m:.1f} min" for i, m in enumerate(per_rec.minutes)])
    ax[0].set_ylabel("annotated frames"); ax[0].legend(frameon=False)
    ax[1].bar(x - 0.2, per_rec.fish, 0.4, label="fish annotations", color="#009E73")
    ax[1].bar(x + 0.2, per_rec.frames_with_2plus, 0.4, label="frames with 2+ fish", color="#CC79A7")
    ax[1].set_xticks(x, [f"rec {i + 1}" for i in range(len(per_rec))]); ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_data_counts.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    for a, (col, scale, name) in zip(ax, (("fork_mm", 10, "fork length (cm)"), ("path_mm", 10, "path length (cm)"), ("depth_mm", 1000, "median keypoint depth (m)"))):
        lo, hi = fish[col].min() / scale, fish[col].max() / scale
        bins = np.linspace(lo, hi, 22)
        for part, c in (("train", "#0072B2"), ("held-out", "#D55E00")):
            v = fish[fish.split == part][col] / scale
            a.hist(v, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=c, label=f"{part}, mean {v.mean():{'.2f' if col == 'depth_mm' else '.1f'}}")
            a.hist(v, bins=bins, density=True, histtype="step", color=c)
            a.axvline(v.mean(), color=c, ls="--", lw=2)
        key = {"fork_mm": "fork length (cm)", "path_mm": "path length (cm)", "depth_mm": "depth (m)"}[col]
        a.set_title(f"{name}\nKS D={ks[key]['D']:.2f}, {fmt_p(ks[key]['p'])}", fontsize=9); a.set_xlabel(name); a.legend(frameon=False)
    ax[0].set_ylabel("density")
    fig.tight_layout(); fig.savefig(out / "fig_data_dist.png"); plt.close(fig)
    print(json.dumps({k: v for k, v in tot.items() if k not in ("ks", "fish_summary", "autoencoder")}, indent=1, default=str))
    print("KS:", {k: (round(v["D"], 3), round(v["p"], 3)) for k, v in ks.items()})
    return tot


def ae_config():
    import torch
    cfg = torch.load(AE_CKPT, map_location="cpu", weights_only=False)["config"]
    a = cfg["ae"]
    return dict(input=cfg["input"], arch=cfg["arch"], steps=a["steps"], batch=a["batch"], every_nth_frame=a["every"], patch=a["patch"], mask_ratio=a["mask_ratio"],
                fg_weight=a["fg_weight"], training_frames=a["frames"], recordings=a["recordings"], held_out_blocks={k: len(v) for k, v in a["held_out"].items()})


# ---- stage 2: evaluate the two pose models ------------------------------------------------------------------------------------
def stage_eval(out: Path, device: str, limit: int | None):
    import torch
    from torch.utils.data import DataLoader
    from atlantic_salmon_cv import fishnet_train as ft
    from atlantic_salmon_cv.fish_model import decode_maps, load_checkpoint
    from atlantic_salmon_cv.fishnet_aug import project
    fd, sources, train, val, ck, _ = load_context()
    if limit:
        val = val[:: max(1, len(val) // limit)][:limit]
    in_w, in_h = fd.input_size(sources[0].size, 0.5, 4)
    dcfg = dict(frames=1, gap=1, in_w=in_w, in_h=in_h, stride=4, maxf=8, mean=ck["input"]["mean"], std=ck["input"]["std"])
    ds = fd.FishClips(sources, val, dcfg, None, fd.CACHE_ROOT)
    fish_rows, frame_rows, preds_keep = [], [], {}
    for name, (run, path, _) in MODELS.items():
        model, _cfg = load_checkpoint(path, device)
        rows = ft.collect(model, DataLoader(ds, batch_size=8, num_workers=0), device)
        for r in rows:
            pred = decode_maps(r["h"], r["o"], r["z"], r["K"], 4, THR)
            gt = r["gt"]
            pairs, nearest = ft.match(pred, gt, GATE)
            hit = {gi: (pi, c) for pi, gi, c in pairs}
            blk = f"{sources[r['src']].recording}:{r['idx'] // BLOCK}"
            frame_rows.append(dict(model=name, recording=sources[r["src"]].recording, frame=r["idx"], block=blk, n_gt=len(gt), n_pred=len(pred), n_hit=len(pairs),
                                   fp=len(pred) - len(pairs), is_empty=not gt))
            preds_keep.setdefault((r["src"], r["idx"]), {})[name] = ([p[0] for p in pred], [p[1] for p in pred], r["K"])
            for gi, g in enumerate(gt):
                fk, pa, z = fish_geometry(g)
                rec = dict(model=name, recording=sources[r["src"]].recording, frame=r["idx"], block=blk, gt_index=gi, n_in_frame=len(gt), hit=gi in hit,
                           nearest_mm=nearest[gi] if nearest else float("nan"), gt_fork=fk, gt_path=pa, gt_depth=z)
                if gi in hit:
                    pi, cost = hit[gi]
                    p = pred[pi][0]
                    e3 = np.linalg.norm(p - g, axis=1)
                    e2 = np.linalg.norm(project(p, r["K"]) - project(g, r["K"]), axis=1) * 2.0
                    pf, pp, pz = fish_geometry(p)
                    rec.update(score=float(pred[pi][1]), e3_mean=float(e3.mean()), e2_mean=float(e2.mean()), pred_fork=pf, pred_path=pp, pred_depth=pz,
                               **{f"e3_{k}": float(v) for k, v in enumerate(e3)}, dz=float(np.mean(p[:, 2] - g[:, 2])))
                fish_rows.append(rec)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"{name}: {sum(1 for f in fish_rows if f['model'] == name and f['hit'])}/{sum(1 for f in fish_rows if f['model'] == name)} fish matched")
    pd.DataFrame(fish_rows).to_csv(out / "eval_fish.csv", index=False)
    pd.DataFrame(frame_rows).to_csv(out / "eval_frames.csv", index=False)
    import pickle
    keep = {k: v for k, v in preds_keep.items()}
    (out / "eval_preds.pkl").write_bytes(pickle.dumps(dict(preds=keep, val=val, sources=[s.key for s in sources])))
    analyze(out)


# ---- stage 3: statistics on the saved evaluation ------------------------------------------------------------------------------
def block_table(fish, frames, model):
    f, g = fish[fish.model == model], frames[frames.model == model]
    h = f[f.hit]
    t = pd.DataFrame({"n_gt": f.groupby("block").size(), "hits": h.groupby("block").size(), "sum_e3": h.groupby("block").e3_mean.sum(),
                      "sum_fork": h.assign(v=(h.pred_fork - h.gt_fork).abs() / h.gt_fork * 100).groupby("block").v.sum(),
                      "sum_path": h.assign(v=(h.pred_path - h.gt_path).abs() / h.gt_path * 100).groupby("block").v.sum()})
    t["fp_empty"] = g[g.is_empty].groupby("block").fp.sum()
    t["n_empty"] = g[g.is_empty].groupby("block").size()
    return t.reindex(sorted(set(g.block))).fillna(0.0)


def metrics_from(t, w=None):
    s = (t.mul(w, axis=0) if w is not None else t).sum()
    hits = max(s.hits, 1e-9)
    return dict(recall=s.hits / max(s.n_gt, 1e-9), err3d_mm=s.sum_e3 / hits, fork_abs_pct=s.sum_fork / hits, path_abs_pct=s.sum_path / hits, fp_per_empty_frame=s.fp_empty / max(s.n_empty, 1e-9))


def analyze(out: Path, boot=4000, seed=0):
    fish, frames = pd.read_csv(out / "eval_fish.csv"), pd.read_csv(out / "eval_frames.csv")
    names = list(MODELS)
    tabs = {n: block_table(fish, frames, n) for n in names}
    blocks = tabs[names[0]].index
    rng = np.random.default_rng(seed)
    W = rng.multinomial(len(blocks), np.ones(len(blocks)) / len(blocks), size=boot)        # cluster bootstrap over 300-frame blocks
    res = dict(n_blocks=len(blocks), n_frames=int(len(frames) / len(names)), n_fish=int((fish.model == names[0]).sum()), n_empty_frames=int(frames[(frames.model == names[0])].is_empty.sum()), models={})
    boots = {}
    for n in names:
        pt = metrics_from(tabs[n])
        bs = pd.DataFrame([metrics_from(tabs[n], pd.Series(w, index=blocks)) for w in W])
        boots[n] = bs
        d = fish[(fish.model == n) & fish.hit]
        res["models"][n] = dict(point=pt, ci95={k: [float(bs[k].quantile(0.025)), float(bs[k].quantile(0.975))] for k in bs}, hits=int(d.shape[0]),
                                err3d_median_mm=float(d.e3_mean.median()), err2d_px=float(d.e2_mean.mean()),
                                per_keypoint_mm=[float(d[f"e3_{k}"].mean()) for k in range(6)], fork_signed_pct=float(((d.pred_fork - d.gt_fork) / d.gt_fork * 100).mean()),
                                fork_abs_mm=float((d.pred_fork - d.gt_fork).abs().mean()), path_abs_mm=float((d.pred_path - d.gt_path).abs().mean()),
                                fork_r=pearson(d.gt_fork, d.pred_fork), path_r=pearson(d.gt_path, d.pred_path), depth_bias_mm=float(d.dz.mean()),
                                fp_total=int(frames[frames.model == n].fp.sum()), fp_on_empty=int(frames[(frames.model == n) & frames.is_empty].fp.sum()))
    a, b = names
    res["difference_autoencoder_minus_imagenet"] = {k: dict(point=res["models"][b]["point"][k] - res["models"][a]["point"][k],
                                                            ci95=[float((boots[b][k] - boots[a][k]).quantile(0.025)), float((boots[b][k] - boots[a][k]).quantile(0.975))])
                                                    for k in res["models"][a]["point"]}
    # who finds which fish
    ha = fish[fish.model == a].set_index(["recording", "frame", "gt_index"]).hit
    hb = fish[fish.model == b].set_index(["recording", "frame", "gt_index"]).hit
    res["detection_overlap"] = dict(both=int((ha & hb).sum()), only_imagenet=int((ha & ~hb).sum()), only_autoencoder=int((~ha & hb).sum()), neither=int((~ha & ~hb).sum()))
    # distribution of per-fish error: KS between models, and paired difference on fish both found
    ea, eb = fish[(fish.model == a) & fish.hit].e3_mean, fish[(fish.model == b) & fish.hit].e3_mean
    d_, p_ = ks_2samp(ea, eb)
    both = pd.concat([fish[fish.model == a].set_index(["recording", "frame", "gt_index"]).e3_mean, fish[fish.model == b].set_index(["recording", "frame", "gt_index"]).e3_mean], axis=1, keys=["a", "b"]).dropna()
    blk = fish[fish.model == a].set_index(["recording", "frame", "gt_index"]).block.reindex(both.index)
    diffs = (both.b - both.a).groupby(blk).agg(["sum", "count"])
    bd = np.array([(w * diffs["sum"].to_numpy()).sum() / max((w * diffs["count"].to_numpy()).sum(), 1) for w in rng.multinomial(len(diffs), np.ones(len(diffs)) / len(diffs), size=boot)])
    res["error_distribution"] = dict(ks_D=d_, ks_p=p_, n_a=int(len(ea)), n_b=int(len(eb)), paired_n=int(len(both)), paired_mean_diff_mm=float((both.b - both.a).mean()),
                                     paired_diff_ci95=[float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))])
    # what the error depends on
    cor = {}
    for n in names:
        d = fish[(fish.model == n) & fish.hit]
        r1, p1, n1 = spearman(d.gt_depth, d.e3_mean)
        r2, p2, n2 = spearman(d.gt_fork, d.e3_mean)
        r3, p3, n3 = spearman(d.score, d.e3_mean)
        allf = fish[fish.model == n]
        r4, p4, n4 = spearman(allf.gt_depth, allf.hit.astype(float))
        r5, p5, n5 = spearman(allf.n_in_frame, allf.hit.astype(float))
        cor[n] = {"3D error vs depth": dict(rho=r1, p=p1, n=n1), "3D error vs fish length": dict(rho=r2, p=p2, n=n2), "3D error vs detection score": dict(rho=r3, p=p3, n=n3),
                  "detected vs depth": dict(rho=r4, p=p4, n=n4), "detected vs fish in frame": dict(rho=r5, p=p5, n=n5)}
    res["correlations_spearman"] = cor
    save_json(out / "eval_results.json", res)
    lines = ["| model | recall | 3D err (mm) | median | fork abs % | path abs % | FP/empty frame |", "|---|---|---|---|---|---|---|"]
    for n in names:
        m, c = res["models"][n]["point"], res["models"][n]["ci95"]
        lines.append(f"| {n} | {m['recall'] * 100:.0f}% ({c['recall'][0] * 100:.0f}-{c['recall'][1] * 100:.0f}) | {m['err3d_mm']:.1f} ({c['err3d_mm'][0]:.1f}-{c['err3d_mm'][1]:.1f}) | "
                     f"{res['models'][n]['err3d_median_mm']:.1f} | {m['fork_abs_pct']:.1f} ({c['fork_abs_pct'][0]:.1f}-{c['fork_abs_pct'][1]:.1f}) | {m['path_abs_pct']:.1f} | {m['fp_per_empty_frame']:.3f} |")
    (out / "eval_table.md").write_text("\n".join(lines) + f"\n\n95% intervals: bootstrap over {len(blocks)} blocks of {BLOCK} frames. n = {res['n_fish']} fish, {res['n_frames']} frames.\n", encoding="utf-8")
    print("\n".join(lines))
    return res


# ---- stage 4: figures from the saved results ----------------------------------------------------------------------------------
def ae_figures(out: Path):
    h = json.loads((AE_RUN / "history.json").read_text())
    tr = [(r["step"], r["train"]["total"]) for r in h if "train" in r]
    ev = [(r["step"], r["val"]["rgb"], r["val"]["depth"]) for r in h if "val" in r]
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    ax[0].plot(*zip(*tr), color="#444444", lw=1); ax[0].set_yscale("log"); ax[0].set_title("training loss")
    ax[1].plot([e[0] for e in ev], [e[1] for e in ev], "o-", ms=3, color="#D55E00", lw=1); ax[1].set_title("held-out RGB error (normalized)")
    ax[2].plot([e[0] for e in ev], [e[2] for e in ev], "o-", ms=3, color="#009E73", lw=1); ax[2].set_title("held-out depth error (m)")
    for a in ax:
        a.set_xlabel("step")
    fig.tight_layout(); fig.savefig(out / "fig_ae_training.png"); plt.close(fig)
    pics = sorted(AE_RUN.glob("recon_*.jpg"))
    if pics:
        import shutil
        shutil.copy(pics[-1], out / "fig_ae_reconstruction.jpg")


def figures(out: Path):
    ae_figures(out)
    fish, frames = pd.read_csv(out / "eval_fish.csv"), pd.read_csv(out / "eval_frames.csv")
    names = list(MODELS)
    col = {n: MODELS[n][2] for n in names}
    # training curves of the two pose runs
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9))
    for n in names:
        h = json.loads((POSE / "runs" / MODELS[n][0] / "history.json").read_text())
        ev = [(r["step"], r["val_loss"]["total"], r["val"]["err3d"], r["val"]["hits"] / max(r["val"]["n_gt"], 1)) for r in h if "val" in r and r["val"]["hits"]]
        for j in range(3):
            ax[j].plot([e[0] for e in ev], [e[j + 1] for e in ev], "-o", ms=2.5, lw=1, color=col[n], label=n)
    for a, t in zip(ax, ("held-out loss", "held-out 3D error (mm)", "held-out recall")):
        a.set_title(t); a.set_xlabel("step")
    ax[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(out / "fig_pose_curves.png"); plt.close(fig)
    # error distribution and per keypoint
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for n in names:
        d = fish[(fish.model == n) & fish.hit].e3_mean.sort_values().to_numpy()
        ax[0].step(d, np.arange(1, len(d) + 1) / len(d), where="post", color=col[n], label=f"{n} (n={len(d)})")
    ax[0].set_xlabel("per-fish mean 3D keypoint error (mm)"); ax[0].set_ylabel("fraction of matched fish"); ax[0].legend(frameon=False)
    x = np.arange(6)
    for k, n in enumerate(names):
        d = fish[(fish.model == n) & fish.hit]
        ax[1].bar(x + (k - 0.5) * 0.38, [d[f"e3_{j}"].mean() for j in range(6)], 0.38, color=col[n], label=n)
    ax[1].set_xticks(x, [s.replace(" / ", "/\n").replace(" ", "\n", 1) for s in KP], fontsize=7); ax[1].set_ylabel("mean 3D error (mm)")
    fig.tight_layout(); fig.savefig(out / "fig_pose_errors.png"); plt.close(fig)
    # dependence on depth
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for n in names:
        d = fish[(fish.model == n) & fish.hit]
        ax[0].scatter(d.gt_depth / 1000, d.e3_mean, s=10, alpha=0.65, color=col[n], label=n, linewidths=0)
    ax[0].set_xlabel("fish depth (m)"); ax[0].set_ylabel("mean 3D error (mm)"); ax[0].legend(frameon=False)
    bins = np.quantile(fish.gt_depth / 1000, np.linspace(0, 1, 5))
    for k, n in enumerate(names):
        f = fish[fish.model == n]
        cut = pd.cut(f.gt_depth / 1000, bins, include_lowest=True)
        r = f.groupby(cut, observed=True).hit.agg(["mean", "size"])
        ax[1].bar(np.arange(len(r)) + (k - 0.5) * 0.38, r["mean"] * 100, 0.38, color=col[n])
    ax[1].set_xticks(np.arange(len(r)), [f"{iv.left:.1f}-{iv.right:.1f}" for iv in r.index]); ax[1].set_xlabel("fish depth (m), quartiles"); ax[1].set_ylabel("recall (%)")
    fig.tight_layout(); fig.savefig(out / "fig_pose_depth.png"); plt.close(fig)
    # length
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.2))
    for r_, (key, nm) in enumerate((("fork", "fork length"), ("path", "path length"))):
        for c_, n in enumerate(names):
            d = fish[(fish.model == n) & fish.hit]
            a = ax[r_, c_]
            a.scatter(d[f"gt_{key}"] / 10, d[f"pred_{key}"] / 10, s=10, alpha=0.7, color=col[n], linewidths=0)
            lo, hi = d[f"gt_{key}"].min() / 10 * 0.9, d[f"gt_{key}"].max() / 10 * 1.1
            a.plot([lo, hi], [lo, hi], color="#555555", lw=0.8)
            a.set_title(f"{n}: {nm}\nr={pearson(d[f'gt_{key}'], d[f'pred_{key}']):.2f}, MAE {np.abs(d[f'pred_{key}'] - d[f'gt_{key}']).mean() / 10:.1f} cm", fontsize=8.5)
            a.set_xlabel("annotated (cm)"); a.set_ylabel("predicted (cm)")
    fig.tight_layout(); fig.savefig(out / "fig_pose_length.png"); plt.close(fig)
    qualitative(out)
    hard_cases(out)
    confusion(out)


def qualitative(out: Path, n_show=4):
    import pickle
    import cv2
    from atlantic_salmon_cv.fishnet_aug import project
    fd, sources, _, _, _, _ = load_context()
    blob = pickle.loads((out / "eval_preds.pkl").read_bytes())
    fish = pd.read_csv(out / "eval_fish.csv")
    keys = [k for k in blob["preds"] if sources[k[0]].frames.get(k[1])]
    rng = np.random.default_rng(3)
    pick = [keys[i] for i in rng.choice(len(keys), min(n_show, len(keys)), replace=False)]
    names = list(MODELS)
    fig, ax = plt.subplots(len(pick), 2, figsize=(8.5, 2.45 * len(pick)))
    ax = np.atleast_2d(ax)
    for r_, (si, idx) in enumerate(pick):
        s = sources[si]
        rgb, _, Ks = fd.read_cache_entry(fd.frame_file(s, idx, fd.CACHE_ROOT))
        img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        for c_, n in enumerate(names):
            a = ax[r_, c_]
            a.imshow(img); a.axis("off")
            for g in s.frames[idx]:
                u = project(np.asarray(g), Ks)
                a.plot(u[:, 0], u[:, 1], "-o", color="white", ms=3, lw=1.2)
            P, sc, K = blob["preds"][(si, idx)][n]
            for p in P:
                u = project(p, K)
                a.plot(u[:, 0], u[:, 1], "-o", color=MODELS[n][2], ms=3, lw=1.2)
            if r_ == 0:
                a.set_title(f"{n}\n(white: annotation)", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out / "fig_pose_examples.png"); plt.close(fig)


def hard_cases(out: Path, per_kind=2, occ_margin_mm=100.0):
    """Fish a 2D method would struggle with. occlusion = share of the 6 annotated keypoints with something clearly closer to the camera at
    the same pixel (depth map more than `occ_margin_mm` in front of the keypoint). tilt = angle of the snout-to-fork axis out of the image
    plane (90 deg = pointing at the camera, where the 2D length collapses). Writes hard_cases.csv, hard_summary.json, fig_pose_hard.png."""
    import pickle
    import cv2
    from atlantic_salmon_cv.fishnet_aug import project
    fd, sources, _, _, _, _ = load_context()
    blob = pickle.loads((out / "eval_preds.pkl").read_bytes())
    fish = pd.read_csv(out / "eval_fish.csv")
    names = list(MODELS)
    rec_index = {s.recording: i for i, s in enumerate(sources)}
    rows, cache = [], {}
    for (rec, frame, gi), g in fish[fish.model == names[0]].groupby(["recording", "frame", "gt_index"]):
        si = rec_index[rec]
        P = np.asarray(sources[si].frames[frame][gi])
        if (si, frame) not in cache:
            _, depth, Ks = fd.read_cache_entry(fd.frame_file(sources[si], frame, fd.CACHE_ROOT))
            cache[(si, frame)] = (depth, Ks)
        depth, Ks = cache[(si, frame)]
        uv = project(P, Ks)
        occ = []
        for (u, v), z in zip(uv, P[:, 2]):
            x0, y0 = int(round(u)), int(round(v))
            win = depth[max(0, y0 - 2):y0 + 3, max(0, x0 - 2):x0 + 3]
            win = win[win > 0]
            occ.append(bool(len(win)) and float(np.median(win)) < z - occ_margin_mm)
        fk = float(np.linalg.norm(P[0] - P[-1]))
        tilt = float(np.degrees(np.arcsin(min(1.0, abs(P[0, 2] - P[-1, 2]) / fk))))
        row = dict(recording=rec, frame=frame, gt_index=gi, occlusion=float(np.mean(occ)), tilt_deg=tilt)
        for n in names:
            m = fish[(fish.model == n) & (fish.recording == rec) & (fish.frame == frame) & (fish.gt_index == gi)].iloc[0]
            row[f"hit_{n}"], row[f"e3_{n}"] = bool(m.hit), (float(m.e3_mean) if m.hit else np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "hard_cases.csv", index=False)
    summ = {}
    for col, edges, lab in (("occlusion", [-0.01, 0.0, 0.34, 1.0], ["none", "1-2 of 6", "3+ of 6"]), ("tilt_deg", [-1, 20, 40, 91], ["<20 deg", "20-40 deg", ">40 deg"])):
        cut = pd.cut(df[col], edges, labels=lab)
        summ[col] = {str(k): dict(n=int(len(g)), **{f"recall_{n}": float(g[f"hit_{n}"].mean()) for n in names},
                                  **{f"err3d_{n}": float(g[f"e3_{n}"].mean()) for n in names}) for k, g in df.groupby(cut, observed=True)}
    save_json(out / "hard_summary.json", summ)
    # the figure: fish both models find, ranked by how hard they are
    ok = df[df[f"hit_{names[1]}"]]
    pick = list(ok.sort_values("occlusion", ascending=False).head(per_kind).index) + [i for i in ok.sort_values("tilt_deg", ascending=False).index if i not in ok.sort_values("occlusion", ascending=False).head(per_kind).index][:per_kind]
    fig, ax = plt.subplots(len(pick), 3, figsize=(11, 2.5 * len(pick)), gridspec_kw=dict(width_ratios=[1.6, 1.6, 1]))
    for r_, i in enumerate(pick):
        d = df.loc[i]
        si = rec_index[d.recording]
        s = sources[si]
        rgb, _, Ks = fd.read_cache_entry(fd.frame_file(s, int(d.frame), fd.CACHE_ROOT))
        img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        G = np.asarray(s.frames[int(d.frame)][int(d.gt_index)])
        pr = blob["preds"][(si, int(d.frame))]
        best = {}
        for c_, n in enumerate(names):
            a = ax[r_, c_]
            a.imshow(img); a.axis("off")
            u = project(G, Ks); a.plot(u[:, 0], u[:, 1], "-o", color="white", ms=3, lw=1.2)
            P = min(pr[n][0], key=lambda p: np.linalg.norm(p - G, axis=1).mean(), default=None) if pr[n][0] else None
            if P is not None:
                best[n] = P
                u = project(P, pr[n][2]); a.plot(u[:, 0], u[:, 1], "-o", color=MODELS[n][2], ms=3, lw=1.2)
            if r_ == 0:
                a.set_title(n, fontsize=9)
        a = ax[r_, 2]
        a.plot(G[:, 0] / 1000, G[:, 2] / 1000, "-o", color="#333333", ms=3, lw=1.2, label="annotation")
        for n, P in best.items():
            a.plot(P[:, 0] / 1000, P[:, 2] / 1000, "-o", color=MODELS[n][2], ms=3, lw=1.2, label=n)
        a.set_xlabel("x (m)"); a.set_ylabel("depth z (m)"); a.invert_yaxis(); a.set_aspect("equal", adjustable="datalim")
        a.set_title(f"top-down | occluded {d.occlusion * 6:.0f}/6, tilt {d.tilt_deg:.0f} deg", fontsize=8.5)
        if r_ == 0:
            a.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(out / "fig_pose_hard.png"); plt.close(fig)
    print(json.dumps(summ, indent=1))
    return df


def threshold_sweep(out: Path, gates=(50.0, 100.0, 150.0)):
    """Recall / precision / 3D error of the saved held-out predictions at different match gates (mean keypoint distance, mm)."""
    import pickle
    from atlantic_salmon_cv import fishnet_train as ft
    fd, sources, train, val, ck, _ = load_context()
    d = pickle.loads((out / "eval_preds.pkl").read_bytes())
    rows = []
    for name in MODELS:
        for g in gates:
            tp = n_gt = n_pred = 0
            errs = []
            for (si, idx), by in d["preds"].items():
                pts, sc, _K = by[name]
                pred = list(zip(pts, sc))
                gt = [np.asarray(P, float) for P in sources[si].frames.get(idx, [])]
                pairs, _ = ft.match(pred, gt, g)
                tp += len(pairs); n_gt += len(gt); n_pred += len(pred)
                errs += [float(np.linalg.norm(pred[pi][0] - gt[gi], axis=1).mean()) for pi, gi, _c in pairs]
            rows.append(dict(model=name, gate_mm=g, found=tp, n_gt=n_gt, recall=tp / n_gt, precision=tp / max(n_pred, 1), n_pred=n_pred,
                             err3d_mm=float(np.mean(errs)) if errs else float("nan")))
    df = pd.DataFrame(rows)
    df.to_csv(out / "threshold_sweep.csv", index=False)
    lines = ["| model | gate (mm) | fish found | recall | precision | 3D error (mm) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.model} | {r.gate_mm:.0f} | {r.found}/{r.n_gt} | {r.recall:.2f} | {r.precision:.2f} | {r.err3d_mm:.1f} |" for r in df.itertuples()]
    (out / "threshold_sweep.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for name, (_, _, c) in MODELS.items():
        t = df[df.model == name]
        for a_, k in zip(ax, ("recall", "precision", "err3d_mm")):
            a_.plot(t.gate_mm, t[k], marker="o", color=c, label=name)
    for a_, t in zip(ax, ("recall", "precision", "3D error of matched fish (mm)")):
        a_.set_title(t, fontsize=10); a_.set_xlabel("match gate (mm)"); a_.set_xticks(list(gates))
    ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(out / "fig_threshold_sweep.png", dpi=150); plt.close()


def train_fit(out: Path, device: str):
    """Both final models on the training frames, no augmentation: how many annotated training fish they find (the fit, not generalisation)."""
    import torch
    from torch.utils.data import DataLoader
    from atlantic_salmon_cv import fishnet_train as ft
    from atlantic_salmon_cv.fish_model import decode_maps, load_checkpoint
    fd, sources, train, val, ck, _ = load_context()
    in_w, in_h = fd.input_size(sources[0].size, 0.5, 4)
    dcfg = dict(frames=1, gap=1, in_w=in_w, in_h=in_h, stride=4, maxf=8, mean=ck["input"]["mean"], std=ck["input"]["std"])
    ds = fd.FishClips(sources, train, dcfg, None, fd.CACHE_ROOT)
    res = {}
    for name, (_, path, _) in MODELS.items():
        model, _cfg = load_checkpoint(path, device)
        n_gt = hits = fp_empty = n_empty = 0
        errs = []
        for r in ft.collect(model, DataLoader(ds, batch_size=8, num_workers=0), device):
            pred = decode_maps(r["h"], r["o"], r["z"], r["K"], 4, THR)
            gt = r["gt"]
            pairs, _ = ft.match(pred, gt, GATE)
            n_gt += len(gt); hits += len(pairs)
            errs += [float(np.linalg.norm(pred[pi][0] - gt[gi], axis=1).mean()) for pi, gi, _c in pairs]
            if not gt:
                n_empty += 1; fp_empty += len(pred)
        res[name] = dict(train_frames=len(train), fish=n_gt, found=hits, recall=hits / max(n_gt, 1), err3d_mm=float(np.mean(errs)) if errs else None,
                         empty_frames=n_empty, detections_on_empty=fp_empty)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        print(name, res[name])
    save_json(out / "train_fit.json", res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("data", "eval", "figs", "stats", "curves", "sweep", "trainfit", "all"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "paper"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="evaluate only this many held-out frames (for testing)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.stage in ("data", "all"):
        stage_data(out)
    if a.stage in ("eval", "all"):
        import torch
        stage_eval(out, a.device or ("cuda" if torch.cuda.is_available() else "cpu"), a.limit)
    if a.stage == "stats":
        analyze(out)
    if a.stage in ("curves", "all"):
        import torch
        curves(out, a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if a.stage in ("figs", "all"):
        figures(out)
    if a.stage == "sweep":
        threshold_sweep(out)
    if a.stage == "trainfit":
        import torch
        train_fit(out, a.device or ("cuda" if torch.cuda.is_available() else "cpu"))



def confusion(out: Path):
    """Detection outcomes for each model. Fish level: matched (TP), annotated fish not found (FN), detections with no annotated fish
    (FP, split into those on empty frames and those on frames that have other annotated fish). There is no fish-level true negative.
    Frame level: does the model output any detection on a frame with / without annotated fish."""
    fish, frames = pd.read_csv(out / "eval_fish.csv"), pd.read_csv(out / "eval_frames.csv")
    res, fig, ax = {}, *plt.subplots(1, 2, figsize=(7.4, 3.0))
    for c_, n in enumerate(MODELS):
        f, g = fish[fish.model == n], frames[frames.model == n]
        tp, fn = int(f.hit.sum()), int((~f.hit).sum())
        fp_e, fp_l = int(g[g.is_empty].fp.sum()), int(g[~g.is_empty].fp.sum())
        pos, neg = g[~g.is_empty], g[g.is_empty]
        fm = np.array([[int((pos.n_pred > 0).sum()), int((pos.n_pred == 0).sum())], [int((neg.n_pred > 0).sum()), int((neg.n_pred == 0).sum())]])
        res[n] = dict(fish=dict(tp=tp, fn=fn, fp_on_empty_frames=fp_e, fp_on_labeled_frames=fp_l, precision=tp / max(tp + fp_e + fp_l, 1), recall=tp / max(tp + fn, 1)),
                      frames=dict(labeled_detected=int(fm[0, 0]), labeled_no_detection=int(fm[0, 1]), empty_detected=int(fm[1, 0]), empty_clean=int(fm[1, 1])))
        a = ax[c_]
        a.imshow(fm, cmap="Blues", vmin=0, vmax=fm.max() * 1.3)
        for i in range(2):
            for j in range(2):
                a.text(j, i, str(fm[i, j]), ha="center", va="center", color="white" if fm[i, j] > fm.max() * 0.55 else "black", fontsize=11)
        a.set_xticks([0, 1], ["any detection", "none"]); a.set_yticks([0, 1], [f"has fish\n({len(pos)})", f"empty\n({len(neg)})"])
        a.set_title(n, fontsize=9); a.grid(False)
    ax[0].set_ylabel("annotated frame"); fig.supxlabel("model output on the frame", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig_confusion_frames.png"); plt.close(fig)
    save_json(out / "confusion.json", res)
    lines = ["| model | found (TP) | missed (FN) | extra on empty frames (FP) | extra on fish frames (FP) | precision | recall |", "|---|---|---|---|---|---|---|"]
    for n, r in res.items():
        r = r["fish"]
        lines.append(f"| {n} | {r['tp']} | {r['fn']} | {r['fp_on_empty_frames']} | {r['fp_on_labeled_frames']} | {r['precision']:.2f} | {r['recall']:.2f} |")
    (out / "confusion_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines)); print(json.dumps({n: r["frames"] for n, r in res.items()}))


def curves(out: Path, device: str):
    """Threshold sweeps for both models. Frame level ROC: a frame's score is its highest detection score, the label is "has an annotated fish".
    Fish level: recall against false positives per frame (FROC) and precision-recall, from the detections above each threshold.
    Also per-recording results."""
    import torch
    from torch.utils.data import DataLoader
    from atlantic_salmon_cv import fishnet_train as ft
    from atlantic_salmon_cv.fish_model import decode_maps, load_checkpoint
    fd, sources, train, val, ck, _ = load_context()
    in_w, in_h = fd.input_size(sources[0].size, 0.5, 4)
    dcfg = dict(frames=1, gap=1, in_w=in_w, in_h=in_h, stride=4, maxf=8, mean=ck["input"]["mean"], std=ck["input"]["std"])
    ds = fd.FishClips(sources, val, dcfg, None, fd.CACHE_ROOT)
    ths = np.round(np.linspace(0.05, 0.95, 19), 2)
    res, fig, ax = {}, *plt.subplots(1, 3, figsize=(11, 3.3))
    for name, (run, path, color) in MODELS.items():
        model, _ = load_checkpoint(path, device)
        rows = ft.collect(model, DataLoader(ds, batch_size=8, num_workers=0), device)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        dets = [(decode_maps(r["h"], r["o"], r["z"], r["K"], 4, 0.05), r["gt"]) for r in rows]
        has = np.array([len(g) > 0 for _, g in dets])
        top = np.array([max([s for _, s in d], default=0.0) for d, _ in dets])
        n_gt = int(sum(len(g) for _, g in dets))
        sweep = []
        for t in ths:
            tp = fp = 0
            fp_empty = 0
            for d, g in dets:
                kept = [x for x in d if x[1] >= t]
                pairs, _ = ft.match(kept, g, GATE)
                tp += len(pairs)
                fp += len(kept) - len(pairs)
                fp_empty += len(kept) if not g else 0
            sweep.append(dict(thr=float(t), tp=tp, fp=fp, recall=tp / n_gt, precision=tp / max(tp + fp, 1), fp_per_frame=fp / len(dets), fp_per_empty_frame=fp_empty / max(int((~has).sum()), 1)))
        sw = pd.DataFrame(sweep)
        grid = np.unique(np.concatenate([[0.0], top, [1.01]]))
        tpr = np.array([(top[has] >= t).mean() for t in grid])
        fpr = np.array([(top[~has] >= t).mean() for t in grid])
        o = np.argsort(fpr, kind="stable")
        auc = float(np.trapezoid(tpr[o], fpr[o]))
        res[name] = dict(frame_auc=auc, sweep=sweep)
        ax[0].plot(fpr[o], tpr[o], color=color, label=f"{name} (AUC {auc:.2f})")
        ax[1].plot(sw.fp_per_frame, sw.recall, "-o", ms=3, color=color, label=name)
        ax[2].plot(sw.recall, sw.precision, "-o", ms=3, color=color, label=name)
        i3 = int(np.argmin(np.abs(sw.thr - 0.3)))
        ax[1].plot(sw.fp_per_frame[i3], sw.recall[i3], "o", ms=8, mfc="none", color=color)
        ax[2].plot(sw.recall[i3], sw.precision[i3], "o", ms=8, mfc="none", color=color)
    ax[0].plot([0, 1], [0, 1], color="#999999", lw=0.8)
    ax[0].set_xlabel("false positive rate (empty frames with a detection)"); ax[0].set_ylabel("true positive rate (fish frames with a detection)"); ax[0].set_title("frame-level ROC", fontsize=9)
    ax[1].set_xlabel("false positives per frame"); ax[1].set_ylabel("fish recall"); ax[1].set_title("fish-level FROC (circle: threshold 0.3)", fontsize=9)
    ax[2].set_xlabel("recall"); ax[2].set_ylabel("precision"); ax[2].set_title("fish-level precision-recall", fontsize=9)
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_roc.png"); plt.close(fig)
    # per recording, from the saved evaluation
    fish = pd.read_csv(out / "eval_fish.csv")
    per = []
    for (n, rec), g in fish.groupby(["model", "recording"]):
        h = g[g.hit]
        per.append(dict(model=n, recording=rec, fish=len(g), recall=float(g.hit.mean()), err3d_mm=float(h.e3_mean.mean()), fork_abs_pct=float(((h.pred_fork - h.gt_fork).abs() / h.gt_fork * 100).mean())))
    pd.DataFrame(per).to_csv(out / "per_recording.csv", index=False)
    save_json(out / "curves.json", dict(models=res, per_recording=per))
    print({n: round(r["frame_auc"], 3) for n, r in res.items()}); print(pd.DataFrame(per).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
