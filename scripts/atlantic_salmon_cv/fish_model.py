"""Fish skeleton model: build it, load a checkpoint written by notebooks/fishnet_poc.ipynb, run it on RGB-D frames.

The network takes, per frame, RGB + depth (m) + depth-validity mask at the checkpoint's input size, and outputs on a stride-4
grid a fish-center heatmap, (du, dv) offsets to every keypoint and log z of every keypoint. `decode` turns the peaks into
nk x (x, y, z) mm points in the rectified left camera frame. nk is 6 for the current annotation tool (KEYPOINTS); older
4-point checkpoints still load.

Temporal models take `frames` consecutive frames (channels = 5 * frames; the newest frame first, then older ones `frame_gap`
frames apart). The stem conv starts as "pretrained RGB weights on the newest frame, zeros elsewhere", so a freshly built
temporal model behaves exactly like the single-frame one and learns to use the history through gradients.

    model, cfg = load_checkpoint("outputs/fishnet/fishnet_3f.pt")
    out = infer(model, cfg, [rgb_t2, rgb_t1, rgb_t], [depth_t2, depth_t1, depth_t], K)   # oldest -> newest; a single frame also works
    fish = decode(out, thr=0.3)                                                          # list of (points (nk, 3) mm, score)

Needs the `train` dependency group (torch, timm).
"""

from dataclasses import dataclass

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

KEYPOINTS = ("snout tip", "head / gill cover", "front body", "rear body", "caudal peduncle", "tail fork")   # head to tail
CH_PER_FRAME = 5                                   # R, G, B, depth (m), depth valid
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LOGZ_PRIOR_MM = 540.0                              # median label depth of the first dataset; only the starting point of the depth head


def _widen_stem(enc: nn.Module, in_chans: int, keep_pretrained: bool) -> str:
    """Replace the first 3-channel conv by an `in_chans` conv. With keep_pretrained the pretrained RGB weights go to channels
    0-2 (the newest frame's RGB) and every other channel starts at zero."""
    for name, m in enc.named_modules():
        if isinstance(m, nn.Conv2d) and m.in_channels == 3:
            new = nn.Conv2d(in_chans, m.out_channels, m.kernel_size, m.stride, m.padding, bias=m.bias is not None)
            if keep_pretrained:
                with torch.no_grad():
                    new.weight.zero_()
                    new.weight[:, :3] = m.weight
                    if m.bias is not None:
                        new.bias.copy_(m.bias)
            parent = enc
            *path, last = name.split(".")
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, last, new)
            return name
    raise RuntimeError("no 3-channel conv found")


class SkeletonNet(nn.Module):
    """ConvNeXt encoder + top-down FPN to stride 4 + three heads (heatmap, offsets, log z)."""

    def __init__(self, backbone="convnext_tiny", ch=128, nk=len(KEYPOINTS), in_chans=CH_PER_FRAME, off_scale=32.0,
                 pretrained=False, logz_prior_mm=LOGZ_PRIOR_MM):
        super().__init__()
        self.nk, self.off_scale = nk, off_scale
        self.enc = timm.create_model(backbone, pretrained=pretrained, features_only=True)
        self.stem_name = _widen_stem(self.enc, in_chans, keep_pretrained=pretrained)
        chans = self.enc.feature_info.channels()
        self.lat = nn.ModuleList(nn.Conv2d(c, ch, 1) for c in chans)
        self.smooth = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.GELU())

        def head(o):
            return nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, o, 1))

        self.heat, self.off, self.logz = head(1), head(2 * nk), head(nk)
        if pretrained:                               # priors for a model about to be trained (a checkpoint overwrites all of this)
            nn.init.constant_(self.heat[-1].bias, -2.19)                       # initial P(fish) ~ 0.1, standard CenterNet
            nn.init.constant_(self.logz[-1].bias, float(np.log(logz_prior_mm)))
            with torch.no_grad():                                              # offsets start near 0 instead of random +-18 cells
                self.off[-1].weight.mul_(0.1)
                self.off[-1].bias.zero_()

    def features(self, x):
        """Encoder + top-down feature pyramid: (B, ch, h/4, w/4). Everything the three heads share."""
        feats = self.enc(x)
        y = self.lat[-1](feats[-1])
        for f, lat in zip(reversed(feats[:-1]), reversed(self.lat[:-1])):
            y = F.interpolate(y, size=f.shape[-2:], mode="nearest") + lat(f)
        return self.smooth(y)

    def forward(self, x):
        y = self.features(x)
        return self.heat(y), self.off(y) * self.off_scale, self.logz(y)


def build_model(arch: dict, pretrained: bool = True, logz_prior_mm: float = LOGZ_PRIOR_MM) -> SkeletonNet:
    """SkeletonNet from a checkpoint-style `arch` dict ({backbone, ch, nk, in_chans, off_scale, ...})."""
    m = SkeletonNet(arch.get("backbone", "convnext_tiny"), arch.get("ch", 128), arch["nk"], arch["in_chans"],
                    arch.get("off_scale", 32.0), pretrained=pretrained, logz_prior_mm=logz_prior_mm)
    m.stride = arch.get("stride", 4)
    return m


@dataclass
class Prediction:
    """Raw network output for one frame (CPU tensors) plus what decode needs. Decoding is cheap, so the threshold can change."""

    heat: torch.Tensor      # (h, w) probabilities
    off: torch.Tensor       # (2 nk, h, w) cells
    logz: torch.Tensor      # (nk, h, w)
    Ks: np.ndarray          # [fx, fy, cx, cy] scaled to the network input
    stride: int


def load_checkpoint(path, device: str | None = None):
    """-> (model in eval mode on `device`, config dict). Defaults to CUDA when available."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg["arch"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.device = device
    return model.to(device).eval(), cfg


def frame_channels(rgb_bgr: np.ndarray, depth_mm: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """Network-size BGR uint8 frame + depth (mm, NaN/inf/<=0 = hole) -> (5, h, w) float32: RGB normalised, depth (m, holes 0), valid mask."""
    rgb = (cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    valid = np.isfinite(depth_mm) & (depth_mm > 0)
    dm = np.where(valid, depth_mm, 0).astype(np.float32) / 1000.0
    return np.concatenate([rgb.transpose(2, 0, 1), dm[None], valid[None].astype(np.float32)], 0)


def clip_tensor(rgbs, depths, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    """Frames (NEWEST first) at network size -> (5 * len, h, w)."""
    return torch.from_numpy(np.concatenate([frame_channels(r, d, mean, std) for r, d in zip(rgbs, depths)], 0))


def prepare(cfg: dict, rgb_bgr, depth_mm, K) -> tuple[torch.Tensor, np.ndarray]:
    """Full-size frames + K -> ((5 * frames, h, w) float32 input, K scaled to the input size).

    `rgb_bgr` / `depth_mm` are one frame or a sequence ordered OLDEST -> NEWEST (the live frame last). The network wants
    cfg['arch']['frames'] of them `frame_gap` apart; a shorter sequence is padded by repeating its oldest frame (video start)."""
    c = cfg["input"]
    w, h = c["in_w"], c["in_h"]
    T = cfg["arch"].get("frames", 1)
    if isinstance(rgb_bgr, np.ndarray) and rgb_bgr.ndim == 3:
        rgb_bgr, depth_mm = [rgb_bgr], [depth_mm]
    rgbs, depths = list(rgb_bgr)[::-1][:T], list(depth_mm)[::-1][:T]        # newest first
    while len(rgbs) < T:
        rgbs.append(rgbs[-1]); depths.append(depths[-1])
    small_r = [cv2.resize(r, (w, h), interpolation=cv2.INTER_AREA) for r in rgbs]
    small_d = [cv2.resize(np.ascontiguousarray(d, np.float32), (w, h), interpolation=cv2.INTER_NEAREST) for d in depths]   # nearest: never blend across holes
    K0 = np.asarray(K, np.float64) * (w / rgb_bgr[0].shape[1])
    return clip_tensor(small_r, small_d, c["mean"], c["std"]), K0


@torch.no_grad()
def infer(model: SkeletonNet, cfg: dict, rgb_bgr, depth_mm, K) -> Prediction:
    x, Ks = prepare(cfg, rgb_bgr, depth_mm, K)
    with torch.autocast(model.device, dtype=torch.bfloat16, enabled=model.device == "cuda"):
        h, o, z = model(x[None].to(model.device))
    return Prediction(torch.sigmoid(h.float())[0, 0].cpu(), o.float()[0].cpu(), z.float()[0].cpu(), Ks, model.stride)


def decode_maps(heat, off, logz, Ks, stride=4, thr: float = 0.3, topk: int = 8) -> list[tuple[np.ndarray, float]]:
    """Heatmap peaks above `thr` -> [(nk x 3 keypoints in mm, peak score)], best first. heat (h, w) probabilities, off (2 nk, h, w),
    logz (nk, h, w), Ks = [fx, fy, cx, cy] scaled to the network input."""
    nk = logz.shape[0]
    peaks = (heat == F.max_pool2d(heat[None, None], 3, 1, 1)[0, 0]) & (heat > thr)
    ys, xs = torch.nonzero(peaks, as_tuple=True)
    order = heat[ys, xs].argsort(descending=True)[:topk]
    fx, fy, cx, cy = Ks
    out = []
    for y, x in zip(ys[order], xs[order]):
        d = off[:, y, x].view(nk, 2)
        u = (x + d[:, 0]) * stride
        v = (y + d[:, 1]) * stride
        z = logz[:, y, x].exp()
        out.append((torch.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], -1).double().numpy(), float(heat[y, x])))
    return out


def decode(p: Prediction, thr: float = 0.3, topk: int = 8) -> list[tuple[np.ndarray, float]]:
    return decode_maps(p.heat, p.off, p.logz, p.Ks, p.stride, thr, topk)


def fork_length_mm(P: np.ndarray) -> float:
    """Straight snout-to-tail-fork distance (first to last keypoint)."""
    return float(np.linalg.norm(P[0] - P[-1]))


def path_length_mm(P: np.ndarray) -> float:
    """Length along the skeleton."""
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
