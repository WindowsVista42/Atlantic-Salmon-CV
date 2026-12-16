"""The GPU photometric augmentation (atlantic_salmon_cv.fishnet_gpu_aug) against the CPU one (fishnet_aug.augment_clip): the same seed has
to give the same labels, the same depth input and (up to interpolation of the noise grids) the same RGB input. Synthetic frames, CPU only."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from atlantic_salmon_cv import fishnet_data as fd
from atlantic_salmon_cv import fishnet_gpu_aug as ga
from atlantic_salmon_cv.fish_model import IMAGENET_MEAN, IMAGENET_STD, KEYPOINTS, clip_tensor
from atlantic_salmon_cv.fishnet_aug import AugCfg, augment_clip

H, W = 180, 320
NK = len(KEYPOINTS)
K0 = [160.0, 160.0, W / 2, H / 2]


def frame(seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.stack([0.5 + 0.3 * np.sin(xx / 17 + k) * np.cos(yy / 11 - k) for k in range(3)], -1)
    img += 0.05 * rng.standard_normal(img.shape).astype(np.float32)
    rgb = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    depth = (800 + 3 * xx + 2 * yy + 40 * np.sin(xx / 9)).astype(np.float32)
    depth[rng.random((H, W)) < 0.1] = 0
    depth[:12, :20] = 0
    P = np.stack([np.linspace(-30, 30, NK), np.linspace(-5, 5, NK), np.full(NK, 900.0)], -1)
    return rgb, depth, [P]


def cpu_and_gpu(seed, cfg):
    rgb, depth, fish = frame(seed)
    r, d, K2, f2, info = augment_clip([rgb], [depth], K0, fish, np.random.default_rng(seed), cfg, 4)
    x_cpu = clip_tensor(r, d)
    c = ga.augment_clip_compact([rgb], [depth], K0, fish, np.random.default_rng(seed), cfg, 4)
    b = default_collate([ga.to_item(c)])
    return x_cpu, ga.compose(b, IMAGENET_MEAN, IMAGENET_STD, noise=False), (K2, f2, info), c


NO_NOISE = replace(AugCfg(), noise_sigma=0.0)


@pytest.mark.parametrize("seed", range(24))
def test_same_seed_gives_the_same_augmentation(seed):
    x_cpu, x_gpu, (K2, f2, info), c = cpu_and_gpu(seed, NO_NOISE)
    assert np.allclose(K2, c["K"]) and all(np.allclose(a, b) for a, b in zip(f2, c["fish"])) and info["flip"] == c["info"]["flip"]
    assert x_gpu.shape == x_cpu.shape == (5, H, W) or x_gpu.shape == (1, 5, H, W)
    x_gpu = x_gpu[0]
    assert torch.allclose(x_cpu[3:], x_gpu[3:], atol=1.1e-3)                       # depth (m) and validity: only the rounding to whole mm differs
    err = ((x_cpu[:3] - x_gpu[:3]) * torch.tensor(IMAGENET_STD).view(3, 1, 1)).abs()          # back in 0..1 image units
    assert err.mean() < 0.006 and err.max() < 0.08, (float(err.mean()), float(err.max()))


def test_no_photometric_and_no_depth_changes_nothing_but_the_geometry():
    cfg = replace(AugCfg(), p_photo=0.0, p_depth=0.0)
    for seed in range(5):
        x_cpu, x_gpu, _, _ = cpu_and_gpu(seed, cfg)
        assert torch.allclose(x_cpu, x_gpu[0], atol=1.1e-3)
        err = ((x_cpu[:3] - x_gpu[0, :3]) * torch.tensor(IMAGENET_STD).view(3, 1, 1)).abs()
        assert err.max() < 1.01 / 255                                              # the RGB goes through uint8 on both sides


def test_every_step_is_exercised_and_matches():
    """Each optional step on its own, forced on: if one of them drew its random numbers in another order the images would not agree."""
    base = replace(NO_NOISE, p_depth=0.0, p_light=0.0, p_haze=0.0, p_caustics=0.0, p_blur=0.0, p_motion_blur=0.0, flip=0.0, shift=0.0, p_roll=0.0, p_depth_scale=0.0, zoom=(1.0, 1.0))
    for name in ("p_light", "p_haze", "p_caustics", "p_blur", "p_motion_blur"):
        cfg = replace(base, **{name: 1.0})
        errs = []
        for seed in range(6):
            x_cpu, x_gpu, _, _ = cpu_and_gpu(seed, cfg)
            errs.append(float(((x_cpu[:3] - x_gpu[0, :3]) * torch.tensor(IMAGENET_STD).view(3, 1, 1)).abs().mean()))
        assert max(errs) < 0.006, (name, errs)
    plain = [cpu_and_gpu(s, base)[0] for s in range(3)]                           # sanity: the forced steps really change the image
    forced = [cpu_and_gpu(s, replace(base, p_light=1.0, p_haze=1.0, p_caustics=1.0, p_blur=1.0, p_motion_blur=1.0))[0] for s in range(3)]
    assert all((a[:3] - b[:3]).abs().mean() > 0.02 for a, b in zip(plain, forced))


def test_sensor_noise_has_the_requested_level():
    cfg = replace(AugCfg(), noise_sigma=0.05, p_depth=0.0)
    rgb, depth, fish = frame(1)
    c = ga.augment_clip_compact([rgb], [depth], K0, fish, np.random.default_rng(1), cfg, 4)
    b = default_collate([ga.to_item(c)])
    a = ga.compose(b, IMAGENET_MEAN, IMAGENET_STD, noise=False)[0, :3]
    n = ga.compose(b, IMAGENET_MEAN, IMAGENET_STD, noise=True, generator=None)[0, :3]
    diff = (n - a) * torch.tensor(IMAGENET_STD).view(3, 1, 1)
    nsig = c["nsig"]
    assert nsig > 0 and 0.4 * nsig < float(diff.std()) < 2.2 * nsig                  # std = nsig * (0.4 + intensity), intensity ~ 0.2..0.8


def test_dataset_gpu_mode_gives_the_same_labels_and_a_matching_input(tmp_path):
    src = fd.Source(key="s", svo=tmp_path / "s.svo2", calibration=None, depth_mode="NEURAL_PLUS", K=dict(fx=1, fy=1, cx=0, cy=0), size=(2 * W, 2 * H),
                    fps=30.0, frames={}, num_frames=100)
    rng = np.random.default_rng(0)
    for i in (3, 4):
        rgb, depth, fish = frame(i)
        src.frames[i] = fish
        fd.write_cache_entry(fd.frame_file(src, i, tmp_path), rgb, depth, np.array(K0))
    data = dict(frames=1, gap=1, in_w=W, in_h=H, stride=4, maxf=8, mean=IMAGENET_MEAN, std=IMAGENET_STD, loss_mask=dict(kind="taper_depth", grow=1.0, empty_weight=1.0))
    cfg = NO_NOISE
    cpu = fd.FishClips([src], [(0, 3), (0, 4)], data, cfg, tmp_path, fixed_seed=7)
    gpu = fd.FishClips([src], [(0, 3), (0, 4)], data, cfg, tmp_path, fixed_seed=7, gpu_photo=True)
    assert gpu.gpu_photo and "x" not in gpu[0] and gpu[0]["rgb"].dtype == torch.uint8 and gpu[0]["depth"].dtype == torch.int16
    bc, bg = default_collate([cpu[0], cpu[1]]), gpu.finish_batch(default_collate([gpu[0], gpu[1]]))
    assert set(bc) == set(bg)                                                        # the compact keys are gone, the labels are all there
    for k in bc:
        if k != "x":
            assert torch.allclose(bc[k].float(), bg[k].float(), atol=1e-4), k          # heatmap, offsets, K, loss mask ... identical
    assert bg["x"].shape == bc["x"].shape == (2, 5, H, W) and torch.isfinite(bg["x"]).all()
    err = ((bc["x"][:, :3] - bg["x"][:, :3]) * torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)).abs()
    assert err.mean() < 0.006
    assert not fd.FishClips([src], [(0, 3)], dict(data, frames=3), cfg, tmp_path, gpu_photo=True).gpu_photo    # clips of several frames keep the CPU path
    assert not fd.FishClips([src], [(0, 3)], data, None, tmp_path, gpu_photo=True).gpu_photo                    # and so does evaluation without augmentation
