"""Ablation and seed runs for the pose model. Each variant is a full retrain (same data split, same 20,000 steps) with one thing changed.

    uv run --no-sync python scripts/run_ablation.py run            # train + evaluate every variant that is not finished yet
    uv run --no-sync python scripts/run_ablation.py run --only rgbonly noaug
    uv run --no-sync python scripts/run_ablation.py report         # table with bootstrap intervals -> outputs/ablation/

Resumable: a finished variant (its .pt exists) is skipped, an interrupted one continues from its last.pt.
Progress is in outputs/ablation/status.json and outputs/ablation/run.log.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_analysis as pa  # noqa: E402

POSE = ROOT / "outputs" / "pose_ae"
AE = POSE / "rgbd_ae_ae.pt"
BASE_CMP = ROOT / "outputs" / "paper"

# name -> what differs from the baseline recipe (ImageNet start, RGB-D input, augmentation on, depth-taper loss mask on, seed 0)
VARIANTS = {
    "seed1_imagenet": dict(seed=1),
    "seed1_aeinit": dict(seed=1, init=AE),
    "seed2_imagenet": dict(seed=2),
    "seed2_aeinit": dict(seed=2, init=AE),
    "rgbonly": dict(rgb_only=True),
    "noaug": dict(aug=False),
    "nomask": dict(mask=False),
    "rgbonly_aeinit": dict(rgb_only=True, init=AE),
    "noaug_aeinit": dict(aug=False, init=AE),
}
LABELS = {"seed1_imagenet": "ImageNet start, seed 1", "seed1_aeinit": "autoencoder start, seed 1", "seed2_imagenet": "ImageNet start, seed 2",
          "seed2_aeinit": "autoencoder start, seed 2", "rgbonly": "RGB only (depth and valid zeroed)", "noaug": "no augmentation",
          "nomask": "no loss mask", "rgbonly_aeinit": "RGB only, autoencoder start", "noaug_aeinit": "no augmentation, autoencoder start", "ImageNet start": "ImageNet start, seed 0 (baseline)", "autoencoder start": "autoencoder start, seed 0 (baseline)"}
LOGZ_PRIOR_MM, STRIDE, MAXF, BATCH, WARMUP, LR_ENC, LR_HEAD = 540.0, 4, 8, 16, 300, 1e-4, 4e-4
MASK = dict(kind="taper_depth", grow=1.0, empty_weight=1.0)


def zero_depth_hook(_module, args):
    x = args[0].clone()
    x[:, 3:5] = 0
    return (x,) + tuple(args[1:])


def status_write(out: Path, state: dict):
    (out / "status.json").write_text(json.dumps(state, indent=1))


def evaluate(model, name, sources, val, ck, device):
    import torch
    from torch.utils.data import DataLoader
    from atlantic_salmon_cv import fishnet_data as fd, fishnet_train as ft
    from atlantic_salmon_cv.fish_model import decode_maps
    in_w, in_h = fd.input_size(sources[0].size, 0.5, 4)
    dcfg = dict(frames=1, gap=1, in_w=in_w, in_h=in_h, stride=4, maxf=MAXF, mean=ck["input"]["mean"], std=ck["input"]["std"])
    ds = fd.FishClips(sources, val, dcfg, None, fd.CACHE_ROOT)
    fish_rows, frame_rows = [], []
    for r in ft.collect(model, DataLoader(ds, batch_size=8, num_workers=0), device):
        pred = decode_maps(r["h"], r["o"], r["z"], r["K"], 4, pa.THR)
        gt = r["gt"]
        pairs, nearest = ft.match(pred, gt, pa.GATE)
        hit = {gi: (pi, c) for pi, gi, c in pairs}
        blk = f"{sources[r['src']].recording}:{r['idx'] // pa.BLOCK}"
        frame_rows.append(dict(model=name, recording=sources[r["src"]].recording, frame=r["idx"], block=blk, n_gt=len(gt), n_pred=len(pred), n_hit=len(pairs),
                               fp=len(pred) - len(pairs), is_empty=not gt))
        for gi, g in enumerate(gt):
            fk, pa_, z = pa.fish_geometry(g)
            rec = dict(model=name, recording=sources[r["src"]].recording, frame=r["idx"], block=blk, gt_index=gi, n_in_frame=len(gt), hit=gi in hit,
                       nearest_mm=nearest[gi] if nearest else float("nan"), gt_fork=fk, gt_path=pa_, gt_depth=z)
            if gi in hit:
                pi, _ = hit[gi]
                p = pred[pi][0]
                e3 = np.linalg.norm(p - g, axis=1)
                pf, pp, pz = pa.fish_geometry(p)
                rec.update(score=float(pred[pi][1]), e3_mean=float(e3.mean()), pred_fork=pf, pred_path=pp, pred_depth=pz, **{f"e3_{k}": float(v) for k, v in enumerate(e3)})
            fish_rows.append(rec)
    return pd.DataFrame(fish_rows), pd.DataFrame(frame_rows)


def run_variant(name, v, out, sources, train, val, ck, device, steps, workers, smoke):
    import torch
    from atlantic_salmon_cv import fishnet_data as fd, fishnet_train as ft, rgbd_ae as ae
    from atlantic_salmon_cv.fish_model import build_model
    from atlantic_salmon_cv.fishnet_aug import AugCfg
    seed, rgb_only = v.get("seed", 0), v.get("rgb_only", False)
    aug_cfg = AugCfg()
    in_w, in_h = fd.input_size(sources[0].size, 0.5, STRIDE)
    base = dict(frames=1, gap=1, in_w=in_w, in_h=in_h, stride=STRIDE, maxf=MAXF, mean=ck["input"]["mean"], std=ck["input"]["std"])
    dtr = dict(base, **({"loss_mask": dict(MASK)} if v.get("mask", True) else {}))
    arch = dict(backbone="convnext_tiny", ch=128, nk=len(pa.KP), in_chans=5, off_scale=32.0, stride=STRIDE, frames=1)
    train_ds = fd.FishClips(sources, train, dtr, aug_cfg if v.get("aug", True) else None, fd.CACHE_ROOT)
    val_ds = fd.FishClips(sources, val, base, None, fd.CACHE_ROOT)
    val_aug = fd.FishClips(sources, val, base, aug_cfg, fd.CACHE_ROOT, fixed_seed=123)
    run_name = f"abl_{name}"
    init = v.get("init")
    cfg = ft.make_config(run_name, arch, dtr, sources, train, val, aug_cfg if v.get("aug", True) else None,
                         dict(steps=steps, batch=BATCH, lr_enc=LR_ENC, lr_head=LR_HEAD, warmup=WARMUP, loss_mask=MASK if v.get("mask", True) else None,
                              split=ck["train"].get("split"), logz_prior_mm=LOGZ_PRIOR_MM, run=run_name, variant="1f", init=str(init) if init else "imagenet",
                              seed=seed, ablation=name, rgb_only=rgb_only))
    torch.manual_seed(seed)
    model = build_model(arch, pretrained=True, logz_prior_mm=LOGZ_PRIOR_MM)
    if init is not None:
        ae.init_from_ae(model, init)
    model = model.to(device)
    if rgb_only:
        model.register_forward_pre_hook(zero_depth_hook)
    print(f"==== {run_name}: {len(train)} train / {len(val)} val, {steps} steps, seed {seed}, init {'autoencoder' if init else 'ImageNet'}, "
          f"rgb_only={rgb_only}, aug={v.get('aug', True)}, mask={v.get('mask', True)} ====", flush=True)
    ft.train(model, train_ds, val_ds, out / "runs" / run_name, cfg, steps=steps, batch=BATCH, lr_enc=LR_ENC, lr_head=LR_HEAD, warmup=WARMUP, workers=workers,
             eval_every=1000, ckpt_every=500, log_every=100, device=device, amp=True, stride=STRIDE, thr=pa.THR, extra_val={"val-aug": val_aug}, seed=seed)
    final = out / f"{run_name}.pt"
    ft.save_model(final, model, cfg)
    fish, frames = evaluate(model, name, sources, val, ck, device)
    fish.to_csv(out / f"fish_{name}.csv", index=False)
    frames.to_csv(out / f"frames_{name}.csv", index=False)
    del model, train_ds, val_ds, val_aug
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return fish, frames


def cmd_run(args):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "outputs" / ("ablation_smoke" if args.smoke else "ablation")
    out.mkdir(parents=True, exist_ok=True)
    fd, sources, train, val, ck, _ = pa.load_context()
    if args.smoke:
        train, val = train[:64], val[:32]
    names = args.only or list(VARIANTS)
    state = {n: dict(status="pending") for n in names}
    for n in names:
        if (out / f"fish_{n}.csv").exists():
            state[n] = dict(status="done")
    status_write(out, state)
    for i, n in enumerate(names):
        if state[n]["status"] == "done":
            print(f"skip {n} (done)", flush=True)
            continue
        state[n] = dict(status="running", started=time.strftime("%Y-%m-%d %H:%M:%S"), index=f"{i + 1}/{len(names)}")
        status_write(out, state)
        t0 = time.time()
        try:
            fish, frames = run_variant(n, VARIANTS[n], out, sources, train, val, ck, device, args.steps, args.workers, args.smoke)
        except Exception as e:  # keep going with the next variant; the failed one resumes from last.pt on a rerun
            import traceback
            traceback.print_exc()
            state[n] = dict(status="failed", error=repr(e))
            status_write(out, state)
            continue
        h = fish[fish.hit.astype(bool)]
        state[n] = dict(status="done", minutes=round((time.time() - t0) / 60, 1), recall=round(len(h) / max(len(fish), 1), 3), err3d_mm=round(float(h.e3_mean.mean()), 1) if len(h) else None)
        status_write(out, state)
        print(f"done {n}: {state[n]}", flush=True)
    print("all variants finished", flush=True)


def cmd_report(args):
    out = ROOT / "outputs" / "ablation"
    fish = [pd.read_csv(BASE_CMP / "eval_fish.csv")] + [pd.read_csv(p) for p in sorted(out.glob("fish_*.csv"))]
    frames = [pd.read_csv(BASE_CMP / "eval_frames.csv")] + [pd.read_csv(p) for p in sorted(out.glob("frames_*.csv"))]
    fish, frames = pd.concat(fish, ignore_index=True), pd.concat(frames, ignore_index=True)
    rng = np.random.default_rng(0)
    rows = []
    for m in fish.model.unique():
        t = pa.block_table(fish, frames, m)
        pt = pa.metrics_from(t)
        idx = rng.integers(0, len(t), (4000, len(t)))
        counts = np.stack([np.bincount(r, minlength=len(t)) for r in idx])
        boots = pd.DataFrame([pa.metrics_from(t, pd.Series(c, index=t.index)) for c in counts])
        row = dict(variant=m, label=LABELS.get(m, m))
        for k, nice in [("recall", "recall"), ("err3d_mm", "3D error mm"), ("fork_abs_pct", "fork error %"), ("fp_per_empty_frame", "FP per empty frame")]:
            lo, hi = np.percentile(boots[k], [2.5, 97.5])
            row[nice] = f"{pt[k]:.3f} ({lo:.3f}-{hi:.3f})" if k in ("recall", "fp_per_empty_frame") else f"{pt[k]:.1f} ({lo:.1f}-{hi:.1f})"
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "ablation_table.csv", index=False)
    lines = ["| variant | recall | 3D error (mm) | fork error (%) | FP per empty frame |", "|---|---|---|---|---|"]
    lines += [f"| {r.label} | {r['recall']} | {r['3D error mm']} | {r['fork error %']} | {r['FP per empty frame']} |" for _, r in df.iterrows()]
    (out / "ablation_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--only", nargs="*", choices=list(VARIANTS))
    r.add_argument("--steps", type=int, default=20000)
    r.add_argument("--workers", type=int, default=12)
    r.add_argument("--smoke", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "run":
        if a.smoke:
            a.steps, a.workers = 4, 0
        cmd_run(a)
    else:
        cmd_report(a)


if __name__ == "__main__":
    main()
