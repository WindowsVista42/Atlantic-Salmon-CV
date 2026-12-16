"""The photometric part of the training augmentation on the GPU (single-frame clips).

On the CPU, `fishnet_aug.augment_clip` spends about half of its time on the colour, lighting, haze, caustics, blur and sensor-noise
steps of one RGB image. Here the worker only draws the random numbers of those steps (a few scalars and small noise grids, in exactly
the order `fishnet_aug.photometric` draws them) and the GPU applies them to the whole batch:

    worker:  rgb, depth_clean, depth, K, fish, info, ph, alpha, nsig = augment_clip_compact(rgbs, depths, K, fish, rng, cfg, stride)
    GPU:     x = compose(batch, mean, std)             # (B, 5, H, W), same layout as fish_model.clip_tensor

Geometry and the depth corruption stay on the CPU (they are cheaper, and the labels depend on the geometry). With the same
`np.random.default_rng` seed the worker draws the same numbers as `augment_clip`, so both paths make the same augmentation up to the
interpolation of the noise grids and the sensor noise itself (drawn on the GPU here); tests/test_fishnet_gpu_aug.py checks this.

Only for clips of one frame. Evaluation (no augmentation) and the heavy-augmentation validation set keep the CPU path.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from atlantic_salmon_cv import fishnet_aug as fa

MOTION_K = 15                                    # motion-blur kernels are padded to MOTION_K x MOTION_K (the longest one is 12 x 12)
LIGHT_CELLS, CAUSTIC_CELLS = (2, 4), (5, 10, 20)
SCALARS = ("gamma", "contrast", "expo", "haze_on", "haze_beta", "veil_r", "veil_g", "veil_b", "dmed", "light_on", "light_k1", "light_ca",
           "light_sa", "light_vig", "lamp_on", "lamp_amp", "lamp_cx", "lamp_cy", "lamp_sg", "light_fbm", "caustic_on", "caustic_amp",
           "caustic_rho", "blur_sigma", "nsig")
SI = {n: i for i, n in enumerate(SCALARS)}
SPECK_RGB = (0.9, 0.95, 1.0)


# ---- worker side: draw the numbers ---------------------------------------------------------------------------------------------
def _grids(rng, H, W, cells):
    """The random grids `fishnet_aug.fbm` draws for these octaves, in the same order (the upsampling is left to the GPU)."""
    return [rng.standard_normal((max(2, int(round(c * H / W))), max(2, int(c)))).astype(np.float32) for c in cells]


def identity_photo(H, W) -> dict:
    """Parameters that leave the image unchanged."""
    ph = dict(scalars=np.zeros(len(SCALARS), np.float32), C=np.eye(3, dtype=np.float32), mk=np.zeros((MOTION_K, MOTION_K), np.float32))
    ph["scalars"][[SI["gamma"], SI["contrast"], SI["expo"], SI["dmed"], SI["caustic_rho"]]] = (1.0, 1.0, 1.0, 1000.0, 0.5)
    for i, g in enumerate(_grids(np.random.default_rng(0), H, W, LIGHT_CELLS)): ph[f"lg{i}"] = np.zeros_like(g)
    for i, g in enumerate(_grids(np.random.default_rng(0), H, W, CAUSTIC_CELLS)): ph[f"cs{i}"] = np.zeros_like(g); ph[f"ci{i}"] = np.zeros_like(g)
    return ph


def draw_photo(rng, cfg, H, W, depth_clean) -> dict:
    """The random draws of `fishnet_aug.photometric` for one frame, as arrays of fixed shape."""
    ph = identity_photo(H, W)
    s = ph["scalars"]
    ph["C"] = fa._color_matrix(rng, cfg).astype(np.float32)
    s[SI["gamma"]] = fa._loguniform(rng, *cfg.gamma)
    s[SI["contrast"]] = rng.uniform(*cfg.contrast)
    stops = rng.uniform(-cfg.exposure_stops, cfg.exposure_stops)
    if rng.random() < cfg.p_light:                                        # fishnet_aug._light_field
        strength = cfg.light_strength
        ang = rng.uniform(0, 2 * np.pi) if rng.random() < 0.3 else np.pi / 2
        s[SI["light_on"]], s[SI["light_ca"]], s[SI["light_sa"]] = 1.0, np.cos(ang), np.sin(ang)
        s[SI["light_k1"]] = strength * rng.uniform(-1, 1) * 2
        s[SI["light_vig"]] = rng.uniform(0, strength) * 3
        if rng.random() < 0.4:
            cx, cy, sg = rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), rng.uniform(0.15, 0.45)
            s[SI["lamp_on"]], s[SI["lamp_cx"]], s[SI["lamp_cy"]], s[SI["lamp_sg"]] = 1.0, cx, cy, sg
            s[SI["lamp_amp"]] = strength * rng.uniform(0.3, 1.2)
        s[SI["light_fbm"]] = strength * 0.5
        for i, g in enumerate(_grids(rng, H, W, LIGHT_CELLS)): ph[f"lg{i}"] = g
    if rng.random() < cfg.p_haze:
        veil = rng.uniform(0.05, 0.5) * np.array([rng.uniform(0.2, 0.6), rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0)])
        s[SI["haze_on"]], s[SI["haze_beta"]] = 1.0, rng.uniform(*cfg.haze_beta)
        s[SI["veil_r"]], s[SI["veil_g"]], s[SI["veil_b"]] = veil
        d = np.asarray(depth_clean, np.float32)
        ok = d > 0
        s[SI["dmed"]] = float(np.median(d[ok])) if ok.any() else 1000.0
    if rng.random() < cfg.p_caustics:
        s[SI["caustic_on"]] = 1.0
        s[SI["caustic_amp"]] = rng.uniform(*cfg.caustic_strength)
        s[SI["caustic_rho"]] = rng.uniform(0.5, 0.9)
        for i, g in enumerate(_grids(rng, H, W, CAUSTIC_CELLS)): ph[f"cs{i}"] = g           # the part shared between frames, then the frame's own
        for i, g in enumerate(_grids(rng, H, W, CAUSTIC_CELLS)): ph[f"ci{i}"] = g
    s[SI["blur_sigma"]] = rng.uniform(*cfg.blur_sigma) if rng.random() < cfg.p_blur else 0.0
    motion = rng.random() < cfg.p_motion_blur
    mang, mlen = rng.uniform(0, np.pi), rng.uniform(*cfg.motion_len)
    s[SI["expo"]] = 2.0 ** (stops + rng.normal(0, cfg.flicker))
    if motion:
        n = max(3, int(round(mlen * rng.uniform(0.7, 1.3))))
        k = np.zeros((n, n), np.float32)
        c = (n - 1) / 2
        dx, dy = np.cos(mang) * c, np.sin(mang) * c
        cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
        k /= max(k.sum(), 1)
        o = MOTION_K // 2 - n // 2                                        # cv2.filter2D anchors an n x n kernel at index n // 2
        ph["mk"][o:o + n, o:o + n] = k
    return ph


def augment_clip_compact(rgbs, depths, K, fish, rng, cfg=None, stride=4):
    """`fishnet_aug.augment_clip` for one frame with the photometric part left for the GPU. -> dict with
    rgb (H, W, 3) uint8 BGR after the geometry, depth_clean / depth (H, W) float32 mm (before / after the depth corruption),
    K, fish, info, ph (draw_photo), alpha (H, W) float32 particle opacity in RGB (or None), nsig (sensor-noise std)."""
    cfg = cfg or fa.AugCfg()
    assert len(rgbs) == 1, "the GPU photometric path is for single-frame clips"
    depths = [np.where(np.isfinite(d) & (d > 0), d, 0).astype(np.float32) for d in depths]
    rgbs, depths, K2, fish2, M, info = fa.geometry(rng, cfg, rgbs, depths, K, fish, stride)
    info["M"] = M
    (H, W) = rgbs[0].shape[:2]
    use_depth = rng.random() < cfg.p_depth
    particles = fa._particles(rng, cfg, 1, H, W) if (use_depth and rng.random() < cfg.p_particles) else None
    photo = rng.random() < cfg.p_photo
    clean = depths[0]
    ph = draw_photo(rng, cfg, H, W, clean) if photo else identity_photo(H, W)
    specks = None
    if use_depth:
        depths, specks = fa.depth_corrupt(rng, cfg, depths, particles)
        if rng.random() < cfg.p_depth_off:
            depths = [np.zeros_like(d) for d in depths]
    nsig = 0.0
    if photo or specks is not None:
        nsig = float(rng.uniform(0, cfg.noise_sigma if photo else 0.0))
    ph["scalars"][SI["nsig"]] = nsig
    info.update(particles=particles is not None)
    return dict(rgb=rgbs[0], depth_clean=clean, depth=depths[0], K=K2, fish=fish2, info=info, ph=ph, nsig=nsig,
                alpha=None if specks is None else specks[0])


def to_item(c: dict) -> dict:
    """Compact tensors for the DataLoader (about 1.5 MB per item)."""
    to_mm = lambda d: torch.from_numpy(np.clip(np.rint(d), 0, 32767).astype(np.int16))[None]
    out = dict(rgb=torch.from_numpy(np.ascontiguousarray(c["rgb"][..., ::-1].transpose(2, 0, 1))),          # RGB (3, H, W) uint8
               depth=to_mm(c["depth"]), dclean=to_mm(c["depth_clean"]))
    H, W = c["rgb"].shape[:2]
    a = np.zeros((H, W), np.float32) if c["alpha"] is None else c["alpha"]
    out["alpha"] = torch.from_numpy(np.clip(np.rint(a * 255), 0, 255).astype(np.uint8))[None]
    out["ph_scalars"], out["ph_C"], out["ph_mk"] = (torch.from_numpy(c["ph"][k]) for k in ("scalars", "C", "mk"))
    for k, v in c["ph"].items():
        if k[:2] in ("lg", "cs", "ci"): out[f"ph_{k}"] = torch.from_numpy(v)
    return out


# ---- GPU side: apply them ------------------------------------------------------------------------------------------------------
def _gauss_kernel(sigma: float, device):
    r = (int(round(sigma * 8 + 1)) | 1) // 2                              # cv2.GaussianBlur's own size rule for float images
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
    k = torch.exp(-x * x / (2 * sigma * sigma))
    return k / k.sum(), r


def gblur(t, sigma: float):
    """Gaussian blur of (N, C, H, W) with reflected borders (cv2.GaussianBlur's default)."""
    k, r = _gauss_kernel(sigma, t.device)
    C = t.shape[1]
    t = F.pad(t, (r, r, r, r), mode="reflect")
    t = F.conv2d(t, k.view(1, 1, 1, -1).expand(C, 1, 1, -1).contiguous(), groups=C)
    return F.conv2d(t, k.view(1, 1, -1, 1).expand(C, 1, -1, 1).contiguous(), groups=C)


def fbm_t(grids, H, W, persistence=0.55):
    """`fishnet_aug.fbm` on a batch: grids = list of (B, gh, gw) -> (B, H, W), zero mean and unit std per item."""
    out, amp = 0.0, 1.0
    for g in grids:
        out = out + amp * F.interpolate(g[:, None], size=(H, W), mode="bicubic", align_corners=False)[:, 0]
        amp *= persistence
    out = out - out.mean((1, 2), keepdim=True)
    return out / (out.std((1, 2), unbiased=False, keepdim=True) + 1e-6)


def photometric_batch(rgb, dclean, alpha, ph, noise=True, generator=None):
    """rgb (B, 3, H, W) uint8 RGB, dclean (B, 1, H, W) clean depth (mm), alpha (B, 1, H, W) particle opacity 0..1, ph = dict of the
    `ph_*` batches. -> (B, 3, H, W) float in [0, 1] on the uint8 grid, as `finish_rgb` leaves it."""
    B, _, H, W = rgb.shape
    dev = rgb.device
    s = lambda n: ph["ph_scalars"][:, SI[n]].float().view(B, 1, 1, 1)
    sv = lambda n: ph["ph_scalars"][:, SI[n]].float()
    x = rgb.float() / 255
    x = x ** s("gamma")
    x = (x - 0.5) * s("contrast") + 0.5
    x = x * s("expo")
    x = torch.einsum("bij,bjhw->bihw", ph["ph_C"].float(), x)
    if bool((sv("haze_on") > 0).any()):                                   # depth-dependent veiling light
        d = dclean.float()
        zf = torch.where(d > 0, d, s("dmed")) / 1000.0
        tr = torch.exp(-s("haze_beta") * gblur(zf, 3.0))
        veil = torch.stack([sv("veil_r"), sv("veil_g"), sv("veil_b")], 1).view(B, 3, 1, 1)
        x = x * tr + veil * (1 - tr) * (sv("haze_on").view(B, 1, 1, 1) > 0)
    if bool((sv("light_on") > 0).any()):                                  # uneven lighting
        yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
        u, v = (xx / W - 0.5)[None], (yy / H - 0.5)[None]
        q = lambda n: sv(n).view(B, 1, 1)
        L = 1 + q("light_k1") * (q("light_ca") * u + q("light_sa") * v) - q("light_vig") * (u ** 2 + v ** 2)
        L = L + q("lamp_on") * q("lamp_amp") * torch.exp(-((u - q("lamp_cx")) ** 2 + (v - q("lamp_cy")) ** 2) / (2 * q("lamp_sg").clamp_min(1e-3) ** 2))
        L = L + q("light_fbm") * fbm_t([ph[f"ph_lg{i}"].float() for i in range(len(LIGHT_CELLS))], H, W)
        L = torch.where(q("light_on") > 0, L.clamp(0.3, 2.2), torch.ones_like(L))
        x = x * L[:, None]
    if bool((sv("caustic_on") > 0).any()):                                # thin bright lines where a noise field crosses zero
        rho = sv("caustic_rho").view(B, 1, 1)
        n = rho.sqrt() * fbm_t([ph[f"ph_cs{i}"].float() for i in range(len(CAUSTIC_CELLS))], H, W) \
            + (1 - rho).sqrt() * fbm_t([ph[f"ph_ci{i}"].float() for i in range(len(CAUSTIC_CELLS))], H, W)
        ridge = gblur(torch.exp(-(n / 0.35) ** 2)[:, None], 1.2)[:, 0]
        ridge = (ridge - ridge.mean((1, 2), keepdim=True)) / (ridge.std((1, 2), unbiased=False, keepdim=True) + 1e-6)
        x = x * (1 + (sv("caustic_on") * sv("caustic_amp")).view(B, 1, 1) * ridge * 0.6)[:, None]
    sig = sv("blur_sigma")
    for i in torch.nonzero(sig > 0).flatten().tolist():                   # defocus blur: one sigma per item
        x[i:i + 1] = gblur(x[i:i + 1], float(sig[i]))
    mk = ph["ph_mk"].float()
    for i in torch.nonzero(mk.flatten(1).sum(1) > 0).flatten().tolist():  # motion blur
        r = MOTION_K // 2
        k = mk[i].view(1, 1, MOTION_K, MOTION_K).expand(3, 1, MOTION_K, MOTION_K).contiguous()
        x[i:i + 1] = F.conv2d(F.pad(x[i:i + 1], (r, r, r, r), mode="reflect"), k, groups=3)
    a = alpha.float()
    x = x * (1 - a) + a * torch.tensor(SPECK_RGB, device=dev).view(1, 3, 1, 1)
    nsig = sv("nsig").view(B, 1, 1, 1)
    if noise:
        x = x + torch.randn(x.shape, device=dev, generator=generator) * nsig * (0.4 + x.clamp(0, 1))
    return torch.floor(x.clamp(0, 1) * 255 + 0.5) / 255


def compose(b: dict, mean, std, noise=True, generator=None):
    """The network input (B, 5, H, W) from a batch of `to_item` items on the GPU: RGB normalised, depth (m, holes 0), valid mask."""
    rgb = photometric_batch(b["rgb"], b["dclean"], b["alpha"].float() / 255, b, noise, generator)
    m = torch.tensor(mean, device=rgb.device, dtype=torch.float32).view(1, 3, 1, 1)
    sd = torch.tensor(std, device=rgb.device, dtype=torch.float32).view(1, 3, 1, 1)
    d = b["depth"].float()
    valid = (d > 0).float()
    return torch.cat([(rgb - m) / sd, d / 1000.0 * valid, valid], 1)
