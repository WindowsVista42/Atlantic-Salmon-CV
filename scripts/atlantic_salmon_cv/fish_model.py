"""Fish skeleton model for inference: load a checkpoint written by notebooks/fishnet_poc.ipynb and run it on RGB-D frames.

The network takes RGB + depth (m) + depth-validity mask at the checkpoint's input size and outputs, on a stride-4 grid, a
fish-center heatmap, (du, dv) offsets to the four keypoints and log z of each keypoint. `decode` turns the peaks into
4 x (x, y, z) mm points in the rectified left camera frame. Needs the `train` dependency group (torch, timm).

    model, cfg = load_checkpoint("outputs/fishnet/fishnet_<session>.pt")
    out = infer(model, cfg, rgb_bgr, depth_mm, K)          # K = [fx, fy, cx, cy] of the rectified left camera, full size
    fish = decode(out, thr=0.3)                            # list of (points (4, 3) mm, score)
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

KEYPOINTS = ("snout tip", "mid-body", "caudal peduncle", "tail fork")


def _widen_stem(enc: nn.Module, in_chans: int) -> None:
    for name, m in enc.named_modules():
        if isinstance(m, nn.Conv2d) and m.in_channels == 3:
            new = nn.Conv2d(in_chans, m.out_channels, m.kernel_size, m.stride, m.padding, bias=m.bias is not None)
            parent = enc
            *path, last = name.split(".")
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, last, new)
            return
    raise RuntimeError("no 3-channel conv found")


class SkeletonNet(nn.Module):
    """ConvNeXt encoder + top-down FPN to stride 4 + three heads (heatmap, offsets, log z). Same layout as the notebook."""

    def __init__(self, backbone="convnext_tiny", ch=128, nk=4, in_chans=5, off_scale=32.0):
        super().__init__()
        self.off_scale = off_scale
        self.enc = timm.create_model(backbone, pretrained=False, features_only=True)
        _widen_stem(self.enc, in_chans)
        chans = self.enc.feature_info.channels()
        self.lat = nn.ModuleList(nn.Conv2d(c, ch, 1) for c in chans)
        self.smooth = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.GELU())

        def head(o):
            return nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, o, 1))

        self.heat, self.off, self.logz = head(1), head(2 * nk), head(nk)

    def forward(self, x):
        feats = self.enc(x)
        y = self.lat[-1](feats[-1])
        for f, lat in zip(reversed(feats[:-1]), reversed(self.lat[:-1])):
            y = F.interpolate(y, size=f.shape[-2:], mode="nearest") + lat(f)
        y = self.smooth(y)
        return self.heat(y), self.off(y) * self.off_scale, self.logz(y)


@dataclass
class Prediction:
    """Raw network output for one frame (CPU tensors) plus what decode needs. Decoding is cheap, so the threshold can change."""

    heat: torch.Tensor      # (h, w) probabilities
    off: torch.Tensor       # (8, h, w) cells
    logz: torch.Tensor      # (4, h, w)
    Ks: np.ndarray          # [fx, fy, cx, cy] scaled to the network input
    stride: int


def load_checkpoint(path, device: str | None = None):
    """-> (model in eval mode on `device`, config dict). Defaults to CUDA when available."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    a = cfg["arch"]
    model = SkeletonNet(a["backbone"], a["ch"], a["nk"], a["in_chans"], a.get("off_scale", 32.0))
    model.load_state_dict(ck["state_dict"])
    model.stride = a.get("stride", 4)
    model.device = device
    return model.to(device).eval(), cfg


def prepare(cfg: dict, rgb_bgr: np.ndarray, depth_mm: np.ndarray, K) -> tuple[torch.Tensor, np.ndarray]:
    """Full-size BGR frame + depth (mm, NaN/inf/<=0 = hole) + K -> ((5, h, w) float32 input, K scaled to the input size)."""
    c = cfg["input"]
    w, h = c["in_w"], c["in_h"]
    rgb = cv2.resize(rgb_bgr, (w, h), interpolation=cv2.INTER_AREA)
    d = cv2.resize(np.ascontiguousarray(depth_mm, np.float32), (w, h), interpolation=cv2.INTER_NEAREST)   # nearest: never blend across holes
    rgb = (cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - np.array(c["mean"], np.float32)) / np.array(c["std"], np.float32)
    valid = np.isfinite(d) & (d > 0)
    dm = np.where(valid, d, 0).astype(np.float32) / 1000.0
    x = np.concatenate([rgb.transpose(2, 0, 1), dm[None], valid[None].astype(np.float32)], 0)
    return torch.from_numpy(x), np.asarray(K, np.float64) * (w / rgb_bgr.shape[1])


@torch.no_grad()
def infer(model: SkeletonNet, cfg: dict, rgb_bgr: np.ndarray, depth_mm: np.ndarray, K) -> Prediction:
    x, Ks = prepare(cfg, rgb_bgr, depth_mm, K)
    with torch.autocast(model.device, dtype=torch.bfloat16, enabled=model.device == "cuda"):
        h, o, z = model(x[None].to(model.device))
    return Prediction(torch.sigmoid(h.float())[0, 0].cpu(), o.float()[0].cpu(), z.float()[0].cpu(), Ks, model.stride)


def decode(p: Prediction, thr: float = 0.3, topk: int = 8) -> list[tuple[np.ndarray, float]]:
    """Heatmap peaks above `thr` -> [(4 x 3 keypoints in mm, peak score)], best first."""
    peaks = (p.heat == F.max_pool2d(p.heat[None, None], 3, 1, 1)[0, 0]) & (p.heat > thr)
    ys, xs = torch.nonzero(peaks, as_tuple=True)
    order = p.heat[ys, xs].argsort(descending=True)[:topk]
    fx, fy, cx, cy = p.Ks
    out = []
    for y, x in zip(ys[order], xs[order]):
        d = p.off[:, y, x].view(4, 2)
        u = (x + d[:, 0]) * p.stride
        v = (y + d[:, 1]) * p.stride
        z = p.logz[:, y, x].exp()
        out.append((torch.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], -1).double().numpy(), float(p.heat[y, x])))
    return out


def fork_length_mm(P: np.ndarray) -> float:
    """Straight snout-to-fork distance."""
    return float(np.linalg.norm(P[0] - P[3]))


def path_length_mm(P: np.ndarray) -> float:
    """Length along the 4-point skeleton."""
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
