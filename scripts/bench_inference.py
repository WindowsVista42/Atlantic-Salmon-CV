"""Time per frame of the whole pipeline on a recording: ZED decode + depth, preprocessing, pose network, decoding.

    uv run --no-sync python scripts/bench_inference.py [--frames 150] [--modes NEURAL_PLUS NEURAL_LIGHT]

Frames are read in order from one recording, one at a time (no batching, no overlap between stages), so the total is the latency of a
frame, not the best throughput. The ZED part is grab() (decode, rectify, depth) plus copying image and depth to the CPU. The "NONE" row is the same
without depth, to show what depth costs. Writes outputs/paper/speed.json and speed_table.md. The GPU is shared: run it when nothing else is.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from atlantic_salmon_cv import fishnet_data as fd
from atlantic_salmon_cv.fish_model import decode_maps, load_checkpoint
from atlantic_salmon_cv.zed_io import SvoReader

CKPT = ROOT / "outputs" / "pose_ae" / "pose_aeinit_1f.pt"
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def stats(ms):
    a = np.asarray(ms)
    return dict(mean=float(a.mean()), median=float(np.median(a)), p95=float(np.quantile(a, 0.95)), sd=float(a.std()))


def run(src, mode, model, device, n, amp, in_w, in_h):
    r = SvoReader(src.svo, calibration_file=src.calibration, depth_mode=mode)
    K = np.array(src.K_list()) * (in_w / r.width)
    sync = (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None)
    start = 600
    t = {k: [] for k in ("zed_grab", "zed_copy", "preprocess", "network", "decode")}
    try:
        for j in range(n + 10):
            i = start + j
            t0 = time.perf_counter()
            r._grab(i)
            t1 = time.perf_counter()
            r._cam.retrieve_image(r._left, r._sl.VIEW.LEFT)                                # left view only; the network does not use the right image
            rgb = r._left.get_data()[:, :, :3].copy()
            depth = r.read_depth(i) if mode != "NONE" else np.zeros(rgb.shape[:2], np.float32)
            t2 = time.perf_counter()
            small = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA)
            d = cv2.resize(np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0), (in_w, in_h), interpolation=cv2.INTER_NEAREST)
            valid = (d > 0).astype(np.float32)
            x = np.concatenate([((small[..., ::-1].astype(np.float32) / 255 - MEAN) / STD), (d / 1000 * valid)[..., None], valid[..., None]], 2)
            xt = torch.from_numpy(x).permute(2, 0, 1)[None].to(device)
            sync()
            t3 = time.perf_counter()
            with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=amp and device == "cuda"):
                h, o, z = model(xt)
            h, o, z = torch.sigmoid(h.float()).cpu(), o.float().cpu(), z.float().cpu()      # the copy back also waits for the GPU
            t4 = time.perf_counter()
            decode_maps(h[0, 0], o[0], z[0], K, 4, 0.3)
            t5 = time.perf_counter()
            if j >= 10:                                                                    # the first 10 are warm-up
                for k, v in zip(t, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
                    t[k].append(v * 1000)
    finally:
        r.close()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--modes", nargs="+", default=["NEURAL_PLUS", "NEURAL_LIGHT", "NONE"])
    ap.add_argument("--out", default=str(ROOT / "outputs" / "paper"))
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sources = fd.discover_sources(fd.ANNOTATIONS, min_labeled=5, log=lambda *x: None)
    src = sources[0]
    in_w, in_h = fd.input_size(src.size, 0.5, 4)
    model, _ = load_checkpoint(CKPT, device)
    model.eval()
    res = dict(device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu", recording=src.recording, frames=a.frames, input=f"{in_w}x{in_h}", rows={})
    for amp in (False, True):
        for mode in a.modes:
            t = run(src, mode, model, device, a.frames, amp, in_w, in_h)
            tot = np.sum([t[k] for k in t], 0)
            row = {k: stats(v) for k, v in t.items()}
            row["total"] = stats(tot)
            row["fps"] = float(1000 / tot.mean())
            res["rows"][f"{mode}, network {'bf16' if amp else 'fp32'}"] = row
            print(f"{mode:13s} {'bf16' if amp else 'fp32'}: " + " | ".join(f"{k} {row[k]['mean']:.1f}" for k in t) + f" | total {row['total']['mean']:.1f} ms ({row['fps']:.1f} fps)", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "speed.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    lines = ["| depth mode, network | ZED grab | ZED copy | preprocess | network | decode | total (ms) | fps |", "|---|---|---|---|---|---|---|---|"]
    for k, row in res["rows"].items():
        lines.append(f"| {k} | " + " | ".join(f"{row[c]['mean']:.1f}" for c in ("zed_grab", "zed_copy", "preprocess", "network", "decode")) + f" | {row['total']['mean']:.1f} (p95 {row['total']['p95']:.1f}) | {row['fps']:.1f} |")
    (out / "speed_table.md").write_text("\n".join(lines) + f"\n\n{res['device']}, one recording, {a.frames} consecutive frames, batch 1, mean ms.\n", encoding="utf-8")


if __name__ == "__main__":
    main()
