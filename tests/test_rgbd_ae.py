"""Tests for the masked RGB-D autoencoder (atlantic_salmon_cv.rgbd_ae) on tiny synthetic frames; no recordings or GPU needed."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

from atlantic_salmon_cv import fishnet_data as fd
from atlantic_salmon_cv import rgbd_ae as ae
from atlantic_salmon_cv.fish_model import SkeletonNet, clip_tensor

H, W, PATCH = 96, 128, 16
K0 = [100.0, 100.0, W / 2, H / 2]


def make_source(tmp, name, n=1000):
    return fd.Source(key=name, svo=tmp / f"{name}.svo2", calibration=None, depth_mode="NEURAL_PLUS", K=dict(fx=1, fy=1, cx=0, cy=0),
                     size=(2 * W, 2 * H), fps=30.0, frames={}, num_frames=n)


def write_frames(src, root, idxs, rng):
    for i in idxs:
        rgb = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
        depth = rng.uniform(300, 3000, (H, W)).astype(np.float32)
        depth[:10] = 0                                                     # a strip of holes
        fd.write_cache_entry(fd.frame_file(src, i, root), rgb, depth, np.array(K0))


def test_select_frames_skips_held_out_blocks(tmp_path):
    a, b = make_source(tmp_path, "a", 900), make_source(tmp_path, "b", 300)
    got = ae.select_frames([a, b], {"a": {1}}, every=100, block=300)
    assert {i for si, i in got if si == 0} == {0, 100, 200, 600, 700, 800}      # block 1 (300..599) is held out
    assert {i for si, i in got if si == 1} == {0, 100, 200}


def test_held_out_blocks_come_from_the_validation_samples(tmp_path):
    a = make_source(tmp_path, "a")
    assert ae.held_out_blocks([a], [(0, 10), (0, 650), (0, 700)], block=300) == {"a": {0, 2}}


def batch_of(ds, ks, device="cpu"):
    return ds.prepare(default_collate([ds[k] for k in ks]), device)


def test_items_are_compact_and_prepare_builds_the_network_tensors(tmp_path):
    root, a = tmp_path / "cache", make_source(tmp_path, "a")
    write_frames(a, root, [0, 15], np.random.default_rng(0))
    bg = ae.estimate_backgrounds([a], [(0, 0), (0, 15)], root, n=2)
    ds = ae.AEFrames([a], [(0, 0), (0, 15)], root, bg, patch=PATCH, mask_ratio=0.5, aug=True, fixed_seed=1)
    raw = ds[0]
    assert raw["rgb"].dtype == torch.uint8 and raw["depth"].dtype == torch.int16 and raw["fg"].dtype == torch.uint8
    assert sum(t.numel() * t.element_size() for t in raw.values() if torch.is_tensor(t)) < 0.2 * 11 * H * W * 4        # far smaller than float32 tensors
    b = batch_of(ds, [0, 1])
    assert b["x"].shape == (2, 5, H, W) and b["tgt"].shape == (2, 4, H, W) and b["m"].shape == (2, 1, H, W) and b["w"].shape == (2, 1, H, W)
    assert abs(float(b["m"][0].mean()) - 0.5) < 0.02                                   # half of the 6 x 8 blocks
    hidden = b["m"][0, 0] > 0
    assert torch.all(b["x"][0][:, hidden] == 0) and torch.any(b["tgt"][0][:3, hidden] != 0)    # blanked in the input, still in the target
    assert float(b["w"].min()) >= 1.0
    again = batch_of(ae.AEFrames([a], [(0, 0), (0, 15)], root, bg, patch=PATCH, aug=True, fixed_seed=1), [0, 1])
    assert torch.equal(again["m"], b["m"]) and torch.equal(again["x"], b["x"])        # fixed_seed: repeatable


def test_prepare_matches_the_plain_cpu_conversion(tmp_path):
    """Without augmentation and without blanking, prepare() must give exactly what fish_model.clip_tensor gives for the same frame."""
    root, a = tmp_path / "cache", make_source(tmp_path, "a")
    write_frames(a, root, [0], np.random.default_rng(2))
    ds = ae.AEFrames([a], [(0, 0)], root, None, patch=PATCH, mask_ratio=0.0, aug=False)
    b = batch_of(ds, [0])
    rgb, depth, _ = fd.read_cache_entry(fd.frame_file(a, 0, root))
    ref = clip_tensor([rgb], [depth])
    assert torch.allclose(b["x"][0], ref, atol=1e-5) and torch.allclose(b["tgt"][0], ref[:4], atol=1e-5)
    assert torch.equal(b["vm"][0], ref[4:]) and float(b["m"].sum()) == 0


def test_flip_mirrors_rgb_depth_and_weights_together(tmp_path):
    root, a = tmp_path / "cache", make_source(tmp_path, "a")
    write_frames(a, root, [0], np.random.default_rng(3))
    plain = ae.AEFrames([a], [(0, 0)], root, None, patch=PATCH, mask_ratio=0.0, aug=False)
    flipped = ae.AEFrames([a], [(0, 0)], root, None, patch=PATCH, mask_ratio=0.0, aug=True, fixed_seed=0)
    item = flipped[0]
    if not bool(item["flip"]):                                                        # find a draw that flips
        for seed in range(50):
            flipped.fixed_seed = seed
            item = flipped[0]
            if bool(item["flip"]):
                break
    assert bool(item["flip"])
    item["gain"], item["bias"] = torch.tensor(1.0), torch.tensor(0.0)                  # isolate the flip from the brightness jitter
    p, f = batch_of(plain, [0]), flipped.prepare(default_collate([item]), "cpu")
    assert torch.allclose(f["x"], p["x"].flip(-1), atol=1e-5) and torch.equal(f["vm"], p["vm"].flip(-1))


def test_moving_pixels_count_more(tmp_path):
    root, a = tmp_path / "cache", make_source(tmp_path, "a")
    ds = ae.AEFrames([a], [], root, {}, patch=PATCH)
    bg = np.full((H, W, 3), 100, np.uint8)
    img = bg.copy()
    img[30:60, 40:80] = 220                                                          # something bright and new
    fg = ds.moving(img, bg)
    assert fg[45, 60] == 1.0 and fg[5, 5] == 0.0


def test_loss_ignores_holes_and_weights_blanked_pixels():
    B = 2
    tgt = torch.zeros(B, 4, 8, 8); tgt[:, 3] = 1.0
    vm = torch.ones(B, 1, 8, 8); vm[:, :, :4] = 0
    m = torch.zeros(B, 1, 8, 8); m[:, :, :, :4] = 1
    w = torch.ones(B, 1, 8, 8)
    b = dict(tgt=tgt, vm=vm, m=m, w=w)
    perfect, _ = ae.ae_loss(tgt.clone(), b)
    assert float(perfect) == 0.0
    wrong_hole = tgt.clone(); wrong_hole[:, 3, :4] = 9.0                           # only where depth is a hole
    assert float(ae.ae_loss(wrong_hole, b)[0]) == 0.0
    off_visible, off_hidden = tgt.clone(), tgt.clone()
    off_visible[:, :3, :, 4:] += 1.0
    off_hidden[:, :3, :, :4] += 1.0
    assert float(ae.ae_loss(off_hidden, b)[0]) > 5 * float(ae.ae_loss(off_visible, b)[0])


def test_model_output_shape_and_transfer_into_a_pose_network(tmp_path):
    torch.manual_seed(0)
    net = ae.AENet(pretrained=False)
    assert net(torch.zeros(1, 5, H, W)).shape == (1, 4, H, W)
    path = tmp_path / "ae.pt"
    ae.save_ae(path, net, dict(note="test"))
    state = torch.load(path, weights_only=False)["state_dict"]
    assert state and not any(k.startswith(("base.heat", "base.off", "base.logz")) for k in state)    # pose heads are not saved
    pose = SkeletonNet(pretrained=False)
    heads_before = {k: v.clone() for k, v in pose.state_dict().items() if k.startswith(("heat.", "off.", "logz."))}
    n = ae.init_from_ae(pose, path, log=lambda *_: None)
    assert n > 100
    for k, v in pose.state_dict().items():
        if k.startswith(ae.TRANSFER_PREFIXES):
            assert torch.equal(v, net.state_dict()["base." + k])                      # copied
        else:
            assert torch.equal(v, heads_before[k])                                    # heads untouched


def test_transfer_rejects_a_different_input_width(tmp_path):
    path = tmp_path / "ae.pt"
    ae.save_ae(path, ae.AENet(pretrained=False, in_chans=5), {})
    with pytest.raises(ValueError):
        ae.init_from_ae(SkeletonNet(pretrained=False, in_chans=15), path, log=lambda *_: None)      # 3-frame stem


def test_training_runs_checkpoints_and_resumes(tmp_path):
    torch.manual_seed(0)
    root, a = tmp_path / "cache", make_source(tmp_path, "a")
    frames = [(0, i) for i in range(0, 40, 5)]
    write_frames(a, root, [i for _, i in frames], np.random.default_rng(1))
    bg = ae.estimate_backgrounds([a], frames, root, n=4)
    train = ae.AEFrames([a], frames, root, bg, patch=PATCH)
    val = ae.AEFrames([a], frames[:3], root, bg, patch=PATCH, aug=False, fixed_seed=7)
    run = tmp_path / "run"
    model = ae.AENet(pretrained=False)
    hist = ae.train_ae(model, train, val, run, dict(name="t"), steps=4, batch=2, workers=0, device="cpu", amp=False, warmup=1,
                       eval_every=2, ckpt_every=2, log_every=1, log=lambda *_: None, stop_after=2)
    assert (run / "ae.pt").exists() and (run / "last.pt").exists() and (run / "history.json").exists() and (run / "recon_000002.jpg").exists()
    assert all(np.isfinite(r["train"]["total"]) for r in hist if "train" in r)
    first = torch.load(run / "last.pt", weights_only=False)["step"]
    hist2 = ae.train_ae(ae.AENet(pretrained=False), train, val, run, dict(name="t"), steps=4, batch=2, workers=0, device="cpu", amp=False,
                        warmup=1, eval_every=2, ckpt_every=2, log_every=1, log=lambda *_: None)
    assert first == 2 and torch.load(run / "last.pt", weights_only=False)["step"] == 4
    assert [r["step"] for r in hist2 if "val" in r] == [2, 4]
