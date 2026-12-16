"""FishNet data / augmentation / loss / model checks. CPU only, synthetic data, no ZED SDK."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from atlantic_salmon_cv import fishnet_data as fd
from atlantic_salmon_cv.fish_model import KEYPOINTS, SkeletonNet, decode_maps
from atlantic_salmon_cv.fishnet_aug import AugCfg, augment_clip, fbm, project
from atlantic_salmon_cv.fishnet_train import fish_loss, region_cells

NK = len(KEYPOINTS)
W, H = 256, 192
K0 = [300.0, 300.0, 120.0, 90.0]


def fish_at(x, y, z, length=120.0, yaw=0.0):
    t = np.linspace(0, 1, NK)
    P = np.stack([x + length * (t - 0.5) * np.cos(yaw), y + 10 * np.sin(3 * t), z + length * (t - 0.5) * np.sin(yaw)], -1)
    return P


def scene(rng, n_fish=1):
    rgb = [rng.integers(0, 255, (H, W, 3), dtype=np.uint8) for _ in range(3)]
    dep = [rng.uniform(300, 1500, (H, W)).astype(np.float32) for _ in range(3)]
    fish = [fish_at(rng.uniform(-80, 80) + 150 * i, rng.uniform(-40, 40), rng.uniform(500, 900)) for i in range(n_fish)]
    return rgb, dep, fish


GEOM = AugCfg().enabled(photometric=False, depth=False)


def test_geometry_is_mirrored_in_k_and_labels():
    rng = np.random.default_rng(0)
    saw = dict(flip=0, roll=0, scale=0)
    for _ in range(150):
        rgb, dep, fish = scene(rng, 2)
        r2, d2, K2, f2, info = augment_clip(rgb, dep, K0, fish, rng, GEOM, stride=4)
        M = info["M"]
        ds = info["depth_scale"]
        for P0, P1 in zip(fish, f2):
            expect = project(P0 * ds, K0) @ M[:, :2].T + M[:, 2]          # pixel map applied to the original projection (of the scaled scene)
            assert np.abs(project(P1, K2) - expect).max() < 1e-6
            assert np.allclose(P1[:, 2], P0[:, 2] * ds)
            assert np.allclose(np.linalg.norm(np.diff(P1, axis=0), axis=1), ds * np.linalg.norm(np.diff(P0, axis=0), axis=1))
        saw["flip"] += info["flip"]; saw["roll"] += abs(info["roll_deg"]) > 1; saw["scale"] += abs(info["zoom"] - 1) > 0.02
    assert all(v > 20 for v in saw.values()), saw


def test_dots_stay_under_the_projected_labels():
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:H, 0:W]
    errs = []
    for _ in range(60):
        _, dep, _ = scene(rng, 1)
        fish = [fish_at(rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(650, 800), length=320.0)]     # long: the dots must stay apart
        img = np.zeros((H, W), np.float32)
        for u, v in project(fish[0], K0):
            img += 255 * np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2 * 1.5 ** 2))
        rgb = [np.repeat(img.clip(0, 255).astype(np.uint8)[:, :, None], 3, 2)] * 3
        r2, _, K2, f2, info = augment_clip(rgb, dep, K0, fish, rng, replace(GEOM, p_depth_scale=0.0), stride=4)
        uvs = project(f2[0], K2)
        for k, (u, v) in enumerate(uvs):
            ui, vi, r = int(round(u)), int(round(v)), 6
            if not (r <= ui < W - r and r <= vi < H - r) or np.delete(np.abs(uvs - uvs[k]).max(1), k).min() < 14:
                continue
            w = np.clip(r2[0][vi - r:vi + r + 1, ui - r:ui + r + 1, 0].astype(np.float64) - 8, 0, None)
            if w.sum() < 50:
                continue
            gy, gx = np.mgrid[-r:r + 1, -r:r + 1]
            errs.append(np.hypot(ui + (w * gx).sum() / w.sum() - u, vi + (w * gy).sum() / w.sum() - v))
    assert len(errs) > 150 and np.percentile(errs, 99) < 0.6, (len(errs), np.percentile(errs, 99))


def test_all_frames_of_a_clip_get_the_same_geometry():
    rng = np.random.default_rng(2)
    rgb, dep, fish = scene(rng)
    rgb, dep = [rgb[0]] * 3, [dep[0]] * 3
    r2, d2, *_ = augment_clip(rgb, dep, K0, fish, rng, GEOM)
    assert np.array_equal(r2[0], r2[1]) and np.array_equal(r2[1], r2[2]) and np.array_equal(d2[0], d2[2])


def test_photometric_touches_only_rgb():
    rng = np.random.default_rng(3)
    rgb, dep, fish = scene(rng)
    cfg = AugCfg().enabled(geometry=False, depth=False)
    r2, d2, K2, f2, _ = augment_clip(rgb, dep, K0, fish, rng, cfg)
    assert all(np.array_equal(a, b) for a, b in zip(d2, dep)) and np.allclose(K2, K0)
    assert all(np.array_equal(a, b) for a, b in zip(f2, fish)) and not np.array_equal(r2[0], rgb[0])
    assert r2[0].dtype == np.uint8 and r2[0].shape == rgb[0].shape


def test_depth_aug_touches_only_depth():
    rng = np.random.default_rng(4)
    rgb, dep, fish = scene(rng)
    cfg = replace(AugCfg().enabled(geometry=False, photometric=False), p_particles=0.0)     # particles also draw specks into the RGB
    r2, d2, K2, f2, _ = augment_clip(rgb, dep, K0, fish, rng, cfg)
    assert all(np.array_equal(a, b) for a, b in zip(r2, rgb)) and np.allclose(K2, K0)
    assert all(np.array_equal(a, b) for a, b in zip(f2, fish))
    assert all(np.isfinite(d).all() and (d >= 0).all() for d in d2) and not np.array_equal(d2[0], dep[0])


def test_threshold_noise_hits_the_requested_hole_coverage():
    rng = np.random.default_rng(5)
    rgb, dep, fish = scene(rng)
    zero = dict(p_white=0.0, p_patch=0.0, p_speckle=0.0, p_particles=0.0, p_blocks=0.0, p_depth_off=0.0)
    cfg = replace(AugCfg().enabled(geometry=False, photometric=False), p_hole_patch=1.0, hole_cover=(0.07, 0.07), **zero)
    _, d2, *_ = augment_clip(rgb, dep, K0, fish, rng, cfg)
    assert all(abs((d == 0).mean() - 0.07) < 0.002 for d in d2)
    holes = [d == 0 for d in d2]
    assert not np.array_equal(holes[0], holes[1])           # independent between frames (rho < 1)


def test_particles_leave_holes_false_depth_and_bright_specks():
    rng = np.random.default_rng(6)
    rgb, dep, fish = scene(rng)
    rgb = [np.full((H, W, 3), 60, np.uint8)] * 3
    dep = [np.full((H, W), 1000.0, np.float32)] * 3
    zero = dict(p_white=0.0, p_patch=0.0, p_speckle=0.0, p_hole_patch=0.0, p_blocks=0.0, p_depth_off=0.0)
    cfg = replace(AugCfg().enabled(geometry=False), p_photo=0.0, p_particles=1.0, particle_count=(40, 40), **zero)
    r2, d2, *_ = augment_clip(rgb, dep, K0, fish, rng, cfg)
    assert (d2[0] == 0).any() and ((d2[0] > 0) & (d2[0] < 1000)).any()
    assert r2[0].max() > 100                                   # a particle is bright in the image as well


def test_fbm_is_unit_variance_and_smooth():
    f = fbm(np.random.default_rng(7), 90, 160)
    assert abs(f.mean()) < 1e-3 and abs(f.std() - 1) < 1e-3
    assert np.abs(np.diff(f, axis=1)).mean() < 0.35 * np.abs(f).mean() * 2     # neighbouring pixels are strongly correlated


def test_targets_decode_back_to_the_labels():
    rng = np.random.default_rng(8)
    fish = [fish_at(-90, 0, 700), fish_at(80, 30, 600, yaw=0.4)]
    Ks = np.array(K0)
    hm, t = fd.make_targets(fish, Ks, W // 4, H // 4, 4, 8)
    assert int(t["valid"].sum()) == 2 and (hm == 1).sum() == 2
    off = torch.zeros(2 * NK, H // 4, W // 4)
    lz = torch.zeros(NK, H // 4, W // 4)
    for i in range(2):
        y, x = t["ctr"][i]
        off[:, y, x] = torch.from_numpy(t["off"][i].reshape(-1)); lz[:, y, x] = torch.from_numpy(t["logz"][i])
    dec = decode_maps(torch.from_numpy(hm[0]), off, lz, Ks, 4, thr=0.5)
    assert len(dec) == 2
    for P in fish:
        assert min(np.abs(d[0] - P).max() for d in dec) < 0.05


def test_loss_is_near_zero_for_perfect_outputs():
    rng = np.random.default_rng(9)
    fish = [fish_at(-40, 0, 700)]
    Ks = np.array(K0)
    hm, t = fd.make_targets(fish, Ks, W // 4, H // 4, 4, 8)
    b = {k: torch.from_numpy(v)[None] for k, v in t.items()}
    b["hm"] = torch.from_numpy(hm)[None]; b["K"] = torch.tensor(Ks, dtype=torch.float32)[None]
    rc = region_cells(b)
    assert rc["y"].numel() >= 1 and rc["y"].min() >= 0 and rc["y"].max() < H // 4
    off = torch.zeros(1, 2 * NK, H // 4, W // 4)
    lz = torch.zeros(1, NK, H // 4, W // 4)
    off[rc["b"], :, rc["y"], rc["x"]] = rc["off"].reshape(-1, 2 * NK); lz[rc["b"], :, rc["y"], rc["x"]] = rc["logz"]
    _, parts = fish_loss((torch.logit(b["hm"].clamp(1e-6, 1 - 1e-6)), off, lz), b)
    assert parts["off"] < 1e-5 and parts["z"] < 1e-5 and parts["p3d"] < 1e-4


# ---- sources, cache, splits, dataset ------------------------------------------------------------------------------------
def write_session(root: Path, name: str, svo: Path, frames: dict, keypoints=None, depth="NEURAL", t0=1.0):
    rec = {}
    for i, fish in frames.items():
        rec[str(i)] = dict(status="labeled" if fish else "empty", fish=[dict(kps=[list(map(float, p)) if p is not None else None for p in f]) for f in fish], t=t0)
    doc = dict(meta=dict(svo=str(svo), calibration="c.yml", depth_mode=depth, width=W * 2, height=H * 2, fps=30, K=dict(zip(("fx", "fy", "cx", "cy"), [k * 2 for k in K0]))),
               keypoints=keypoints or list(KEYPOINTS), sessions=[], frames=rec)
    (root / name).mkdir(parents=True)
    (root / name / "labels.json").write_text(json.dumps(doc))


@pytest.fixture
def world(tmp_path):
    svo_a, svo_b = tmp_path / "a.svo2", tmp_path / "b.svo2"
    svo_a.write_bytes(b"x"); svo_b.write_bytes(b"x")
    ann = tmp_path / "ann"
    ann.mkdir()
    f = lambda x: [fish_at(x, 0, 700)]
    write_session(ann, "s1", svo_a, {i: f(i % 50) for i in range(0, 3000, 30)} | {5: []})
    write_session(ann, "s2", svo_a, {10: f(7), 40: [], 60: f(9)}, t0=2.0)               # same recording: merged into one source
    write_session(ann, "s3", svo_b, {i: f(-20) for i in range(100, 700, 20)})
    write_session(ann, "old", svo_b, {1: f(0)}, keypoints=["a", "b", "c", "d"])             # 4 keypoints: ignored
    write_session(ann, "partial", svo_b, {800: [[None] + list(fish_at(0, 0, 700)[1:])]})   # only a partial fish: unusable frame
    return tmp_path, ann


def test_discover_merges_sessions_and_skips_old_formats(world):
    tmp, ann = world
    logs = []
    src = fd.discover_sources(ann, log=logs.append)
    assert [s.recording for s in src] == ["a", "b"]
    a = src[0]
    assert a.sessions == ["s1", "s2"]
    assert len(a.labeled) == 101 and a.empty == [5, 40]                                 # s1: 100 labelled + 1 empty; s2 adds 10 (labelled) and 40 (empty); 60 is in both
    assert np.isclose(a.frames[60][0][:, 0].mean(), 9.0)                                # the later edit of frame 60 (s2) wins
    assert any("old" in m for m in logs)
    assert 800 not in src[1].frames and src[1].partial_fish == 1
    assert fd.summary_rows(src)[0]["labeled"] == len(a.labeled)


def test_split_holds_out_whole_blocks_and_is_reproducible(world):
    tmp, ann = world
    src = fd.discover_sources(ann, log=lambda m: None)
    samples = [(si, i) for si, s in enumerate(src) for i in sorted(s.frames)]
    tr, va = fd.split_samples(src, samples, val_frac=0.2, block=300, seed=3)
    assert tr and va and sorted(tr + va) == sorted(samples)
    blocks = lambda xs: {(src[si].recording, i // 300) for si, i in xs}
    assert not blocks(tr) & blocks(va)
    assert fd.split_samples(src, samples, 0.2, 300, 3) == (tr, va)
    tr2, va2 = fd.split_samples(src, samples, val_recordings=("b",))
    assert all(sample in va2 for sample in samples if src[sample[0]].recording == "b")           # held-out recording: every sample, none in train
    assert not any(src[si].recording == "b" for si, _ in tr2)


def make_cache(src, root, idxs, rng):
    for i in idxs:
        fd.write_cache_entry(fd.frame_file(src, i, root), rng.integers(0, 255, (H, W, 3), dtype=np.uint8),
                             rng.uniform(300, 1500, (H, W)).astype(np.float32), np.array(src.K_list()) * 0.5)


DATA = dict(frames=3, gap=1, in_w=W, in_h=H, stride=4, maxf=8, mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25))


def test_cache_roundtrip_and_clip_dataset(world):
    tmp, ann = world
    root = tmp / "cache"
    src = fd.discover_sources(ann, log=lambda m: None)
    a = src[0]
    rng = np.random.default_rng(0)
    assert fd.wanted_frames(a, [0, 10], frames=3) == [0, 8, 9, 10]
    fd.write_cache_entry(fd.frame_file(a, 0, root), np.zeros((H, W, 3), np.uint8), np.array([[np.nan, 1234.4], [0, -5]], np.float32), np.array(K0))
    r, d, K = fd.read_cache_entry(fd.frame_file(a, 0, root))
    assert d[0, 0] == 0 and d[0, 1] == 1234 and d[1, 0] == 0 and d[1, 1] == 0 and d.dtype == np.float32 and np.allclose(K, K0)
    make_cache(a, root, [30, 29, 28, 60], rng)                                        # frame 60 has no predecessors cached
    samples = fd.make_samples([a], root)
    assert set(samples) == {(0, 0), (0, 30), (0, 60)}                              # labelled frames whose own cache file exists (0 was written above)
    ds = fd.FishClips([a], [(0, 30), (0, 60)], DATA, AugCfg(), root)
    for item in (ds[0], ds[1]):                                                    # frame 60: missing history repeats the newest frame
        assert item["x"].shape == (15, H, W) and item["hm"].shape == (1, H // 4, W // 4) and torch.isfinite(item["x"]).all()
        assert item["off"].shape == (8, NK, 2) and item["logz"].shape == (8, NK)
    plain = fd.FishClips([a], [(0, 60)], DATA, None, root)[0]["x"]
    assert torch.equal(plain[:5], plain[5:10]) and torch.equal(plain[5:10], plain[10:])
    fixed = fd.FishClips([a], [(0, 30)], DATA, AugCfg(), root, fixed_seed=5)
    assert torch.equal(fixed[0]["x"], fixed[0]["x"])


def test_loss_mask_is_opt_in_and_only_touches_the_no_fish_term():
    fish = [fish_at(-40, 0, 700)]
    hm, t = fd.make_targets(fish, np.array(K0), W // 4, H // 4, 4, 8)
    b = {k: torch.from_numpy(v)[None] for k, v in t.items()}
    b["hm"] = torch.from_numpy(hm)[None]; b["K"] = torch.tensor(K0, dtype=torch.float32)[None]
    g = torch.Generator().manual_seed(0)
    out = (torch.randn(1, 1, H // 4, W // 4, generator=g), torch.zeros(1, 2 * NK, H // 4, W // 4), torch.zeros(1, NK, H // 4, W // 4))
    plain, p0 = fish_loss(out, b)
    ones, p1 = fish_loss(out, {**b, "lm": torch.ones(1, 1, H // 4, W // 4)})
    assert np.isclose(p0["hm"], p1["hm"])                                              # a mask of ones changes nothing
    zero, p2 = fish_loss(out, {**b, "lm": torch.zeros(1, 1, H // 4, W // 4)})
    p = torch.sigmoid(out[0]).clamp(1e-4, 1 - 1e-4); pos = (b["hm"] == 1).float()
    only_pos = float(-(torch.log(p) * (1 - p) ** 2 * pos).sum() / pos.sum())
    assert np.isclose(p2["hm"], only_pos, rtol=1e-5) and p2["hm"] < p0["hm"]            # all ignored: positives only
    assert np.isclose(p2["off"], p0["off"]) and np.isclose(p2["z"], p0["z"])            # the other terms are untouched


def test_dataset_loss_mask(world):
    tmp, ann = world
    root = tmp / "cache"
    a = fd.discover_sources(ann, log=lambda m: None)[0]
    make_cache(a, root, [30, 5], np.random.default_rng(0))
    data = {**DATA, "frames": 1}
    assert "lm" not in fd.FishClips([a], [(0, 30)], data, None, root)[0]                  # off by default
    ds = fd.FishClips([a], [(0, 30), (0, 5)], {**data, "loss_mask": dict(kind="taper_depth", empty_weight=0.5)}, AugCfg(), root)
    lab, emp = ds[0], ds[1]
    assert lab["lm"].shape == (1, H // 4, W // 4) and set(lab["lm"].unique().tolist()) <= {0.0, 1.0}
    cy, cx = lab["ctr"][0].tolist()
    assert lab["lm"][0, cy, cx] == 1 and 0 < lab["lm"].mean() < 0.5                       # the fish is inside, most of the frame is ignored
    assert torch.all(emp["lm"] == 0.5) and not emp["valid"].any()                         # an empty frame: weighted negatives everywhere


# ---- model --------------------------------------------------------------------------------------------------------------
def test_temporal_model_starts_as_the_single_frame_rgb_model():
    try:
        m = SkeletonNet(in_chans=15, pretrained=True)
    except Exception as e:                                  # pretrained weights not cached / offline
        pytest.skip(f"pretrained weights unavailable: {e}")
    m.eval()
    x = torch.randn(1, 15, 64, 96)
    y = x.clone()
    y[:, 3:] = torch.randn_like(y[:, 3:]) * 5               # garbage depth, mask and history; the newest RGB is untouched
    with torch.no_grad():
        a, b = m(x), m(y)
    assert all(torch.allclose(p, q, atol=1e-5) for p, q in zip(a, b))
    assert a[1].shape == (1, 2 * NK, 16, 24) and a[2].shape == (1, NK, 16, 24)
    m.train(); m.zero_grad()
    h, o, z = m(x)
    (h.mean() + o.mean() + z.mean()).backward()
    assert float(m.enc.get_submodule(m.stem_name).weight.grad[:, 3:].abs().sum()) > 0          # the zero weights can learn


# ---- evaluation ---------------------------------------------------------------------------------------------------------
def painted_row(fish, Ks, src=0, idx=0, noise_z=0.0):
    hm, t = fd.make_targets(fish, Ks, W // 4, H // 4, 4, 8)
    off = torch.zeros(2 * NK, H // 4, W // 4)
    lz = torch.zeros(NK, H // 4, W // 4)
    for i in range(int(t["valid"].sum())):
        y, x = t["ctr"][i]
        off[:, y, x] = torch.from_numpy(t["off"][i].reshape(-1)); lz[:, y, x] = torch.from_numpy(t["logz"][i]) + noise_z
    return dict(h=torch.from_numpy(hm[0]), o=off, z=lz, K=np.array(Ks), gt=[np.asarray(f) for f in fish], src=src, idx=idx)


def test_evaluate_rows_with_perfect_and_missing_detections():
    from atlantic_salmon_cv.fishnet_train import evaluate_rows
    fish = [fish_at(-60, 0, 700)]
    rows = [painted_row(fish, K0), painted_row([], K0, idx=1)]
    m, per = evaluate_rows(rows, 4, 0.5)
    assert m["hits"] == 1 and m["fp_total"] == 0 and m["err3d"] < 0.05 and m["fork_abs"] < 0.05 and len(per) == 1
    rows[0]["h"] = torch.zeros_like(rows[0]["h"])                     # nothing detected any more
    m, _ = evaluate_rows(rows, 4, 0.5)
    assert m["hits"] == 0 and m["recall"] == 0


def test_track_jitter_separates_steady_from_flickering_depth():
    from atlantic_salmon_cv.fishnet_train import track_jitter
    base = fish_at(0, 0, 700)
    steady = [[(base + [0, 0, 2 * t], 0.9)] for t in range(20)]                    # smooth motion: second difference 0
    rng = np.random.default_rng(0)
    flicker = [[(base + [0, 0, 2 * t + rng.normal(0, 15)], 0.9)] for t in range(20)]
    a, b = track_jitter(steady, base), track_jitter(flicker, base)
    assert a["z_jerk_mm"] < 1e-6 and b["z_jerk_mm"] > 10 and a["n"] == 20
    assert track_jitter(steady, base + [500, 0, 0]) is None                         # the labelled fish is not what was detected
