"""The annotator's working files: VR import, deduplication, the list of frames to review, and what training reads from them."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from atlantic_salmon_cv import review_store as rs  # noqa: E402
from atlantic_salmon_cv.annotations import KEYPOINTS  # noqa: E402

K = dict(fx=999.0, fy=999.0, cx=550.0, cy=350.0)
META = dict(width=1280, height=720, fps=30.0, num_frames=3000, K=K)


def fish(x=0.0, z=700.0, n=6):
    return np.array([[x + 60 * i, 100.0, z] for i in range(n)])


def vr_session(root: Path, name: str, svo: Path, frames: dict, depth_mode="NEURAL_PLUS", calib="c.yml"):
    d = root / name
    d.mkdir(parents=True)
    doc = dict(meta=dict(svo=str(svo), calibration=calib, depth_mode=depth_mode, width=1280, height=720, fps=30.0, num_frames=3000, K=K),
               keypoints=KEYPOINTS, sessions=[], frames=frames)
    (d / "labels.json").write_text(json.dumps(doc))


def labeled(P_list, t=1.0):
    return dict(status="labeled", fish=[dict(kps=P.tolist() if hasattr(P, "tolist") else P) for P in P_list], K=K, t=t)


@pytest.fixture
def svo(tmp_path):
    p = tmp_path / "rec.svo2"
    p.write_bytes(b"x")
    return p


def test_dedup_keeps_the_better_of_two_overlapping_skeletons():
    a, b, c = fish(0), fish(20), fish(500)                 # b is 20 mm from a, c is far away
    kept = rs.dedup([(a, 0.6), (b, 0.9), (c, 0.5)], 100.0)
    assert len(kept) == 2
    assert np.allclose(kept[0][0], b) and kept[0][1] == 0.9           # the 0.9 one survived, not the 0.6 one
    assert np.allclose(kept[1][0], c)
    assert rs.dedup([], 100.0) == []


def test_import_vr_merges_sessions_and_skips_partial_fish(tmp_path, svo):
    root = tmp_path / "annotations"
    part = fish(0).tolist(); part[2] = None
    vr_session(root, "a", svo, {"10": labeled([fish(0)], t=1), "20": dict(status="empty", fish=[], K=K, t=1), "30": labeled([part], t=1), "40": labeled([fish(0), part], t=1)})
    vr_session(root, "b", svo, {"10": labeled([fish(200)], t=2), "5": dict(status="none", fish=[], K=K, t=2)})
    vr_session(root, "other-mode", svo, {"99": labeled([fish(0)])}, depth_mode="NEURAL")       # a different depth mode: not this source
    rf = rs.ReviewFile.create(svo, "c.yml", "NEURAL_PLUS", META, tmp_path / "annotator")
    c = rf.import_vr(root, log=lambda m: None)
    assert sorted(rf.frames) == [10, 20, 40]                  # 30 only had an incomplete fish; 5 was never labelled; 99 is another source
    assert c["incomplete_fish_left_out"] == 2 and sorted(c["sessions"]) == ["a", "b"]
    assert rf.frames[10]["fish"][0]["kps"][0][0] == 200       # the later session wins
    assert len(rf.frames[40]["fish"]) == 1
    assert all(r["state"] == "unreviewed" and r["origin"] == "vr" for r in rf.frames.values())
    assert rf.frames[20]["fish"] == []
    rf.frames[10]["state"] = "confirmed"
    assert rf.import_vr(root, log=lambda m: None)["new"] == 0         # importing again never overwrites what is there
    assert rf.frames[10]["state"] == "confirmed"


def test_working_file_round_trip_and_needs_vr_export(tmp_path, svo):
    rf = rs.ReviewFile.create(svo, "c.yml", "NEURAL_PLUS", META, tmp_path)
    rf.set(7, rs.new_record("confirmed", "model", [(fish(0), 0.8)]))
    rf.set(3, rs.new_record("needs_vr", "probe", [], reason="fish here"))
    rf.set(5, rs.new_record("empty", "vr", []))
    rf.save()
    rf2 = rs.ReviewFile.create(svo, "c.yml", "NEURAL_PLUS", META, tmp_path)
    assert rf2.counts() == dict(unreviewed=0, confirmed=1, empty=1, needs_vr=1)
    assert rf2.state(7) == "confirmed" and rf2.state(99) == "unreviewed"
    out = tmp_path / "needs_vr.json"
    assert rf2.export_needs_vr(out) == 1
    assert json.loads(out.read_text())["frames"] == [dict(frame=3, reason="fish here", origin="probe")]
    rf2.set(7, None)                                          # undoing a decision on a list-only frame removes its record
    assert 7 not in rf2.frames
    frames, meta = rs.training_frames(rf.path)
    assert sorted(frames) == [5, 7] and frames[5] == [] and len(frames[7]) == 1 and meta["depth_mode"] == "NEURAL_PLUS"      # confirmed + empty only; 3 needs VR


def test_scan_cache_is_invalid_for_other_weights(tmp_path):
    sc = rs.ScanCache(tmp_path / "s.json", "w1", 5)
    sc.add(0, 0.9, [(fish(0), 0.9), (fish(300), 0.05)])               # the 0.05 detection is below the storage threshold
    sc.add(5, 0.02, [])
    sc.save()
    again = rs.ScanCache(tmp_path / "s.json", "w1", 5)
    assert sorted(again.frames) == [0, 5] and len(again.frames[0][1]) == 1 and np.allclose(again.frames[0][1][0][0], fish(0), atol=0.1)
    assert again.todo(20) == [10, 15]
    assert rs.ScanCache(tmp_path / "s.json", "w2", 5).frames == {} and rs.ScanCache(tmp_path / "s.json", "w1", 10).frames == {}


def scan_with(fish_frames, empty_frames, best=None):
    sc = {}
    for i in fish_frames:
        sc[i] = (0.9, [(fish(0), 0.9)])
    for i in empty_frames:
        sc[i] = ((best or {}).get(i, 0.01), [])
    return sc


def test_build_list_thins_runs_and_keeps_distance_from_vr_frames():
    frames = {100: dict(state="unreviewed", origin="vr", fish=[])}
    scan = scan_with(range(0, 300, 5), [])                    # a fish in every scanned frame
    items = dict(rs.build_list(frames, scan, 300, spacing=30, near=15))
    kinds = {i: k for i, k in items.items()}
    assert kinds[100] == "vr"
    model = sorted(i for i, k in items.items() if k == "model")
    assert all(abs(i - 100) >= 15 for i in model)             # nothing within 15 frames of the VR label
    assert all(b - a >= 30 for a, b in zip(model, model[1:]))   # about one a second apart
    assert model[0] == 0 and 115 in model                     # the run is followed from the first scanned frame 15 frames after the VR label


def test_build_list_probes_the_least_sure_empty_frame_per_window():
    scan = scan_with([], range(0, 90, 5), best={50: 0.2, 20: 0.05, 65: 0.15})
    items = rs.build_list({}, scan, 90, probe_every=30)
    assert items == [(20, "probe"), (50, "probe"), (65, "probe")]          # the best scored frame of each 30-frame window
    # a window next to a listed frame gets no probe, and nothing is invented where the scan has not been yet
    items = rs.build_list({40: dict(state="unreviewed", origin="vr", fish=[])}, scan, 90, probe_every=30, near=15)
    assert items == [(20, "probe"), (40, "vr"), (55, "probe"), (65, "probe")]      # candidates must be 15 frames from the VR frame
    assert rs.build_list({}, {}, 900) == []


def test_detections_apply_threshold_and_dedup():
    scan = {0: (0.9, [(fish(0), 0.9), (fish(10), 0.5), (fish(400), 0.25), (fish(800), 0.8)])}
    got = rs.detections(scan, 0, 0.3, 100.0)
    assert [round(s, 2) for _, s in got] == [0.9, 0.8]
    assert rs.detections(scan, 0, 0.2, 100.0)[-1][1] == 0.25 and rs.detections(scan, 1, 0.3, 100.0) == []


def test_next_index_walks_unreviewed_and_plain():
    st = ["confirmed", "unreviewed", "empty", "unreviewed", "needs_vr"]
    assert rs.next_index(st, 0, +1, True) == 1 and rs.next_index(st, 1, +1, True) == 3
    assert rs.next_index(st, 3, +1, True) is None and rs.next_index(st, 3, -1, True) == 1
    assert rs.next_index(st, 3, +1, False) == 4 and rs.next_index(st, 0, -1, False) is None


def test_training_reads_only_confirmed_and_empty_frames(tmp_path, svo):
    from atlantic_salmon_cv import fishnet_data as fd
    root = tmp_path / "annotations"
    vr_session(root, "a", svo, {str(i): labeled([fish(0)]) for i in (10, 20, 30)})
    rf = rs.ReviewFile.create(svo, "c.yml", "NEURAL_PLUS", META, tmp_path / "annotator")
    rf.import_vr(root, log=lambda m: None)
    rf.set(10, rs.new_record("confirmed", "vr", [(fish(0), None)]))
    rf.set(20, rs.new_record("needs_vr", "vr", [(fish(0), None)], reason="bad read"))
    rf.set(40, rs.new_record("empty", "probe", []))
    rf.save()
    (src,) = fd.discover_sources(root, log=lambda m: None)
    assert sorted(src.frames) == [10, 40] and src.labeled == [10] and src.empty == [40]      # 30 is still unreviewed, 20 needs VR
    no_review = fd.discover_sources(root, log=lambda m: None, review_root=tmp_path / "nothing")
    assert sorted(no_review[0].frames) == [10, 20, 30]                                       # without a working file the VR sessions are used as before
    # a recording that only exists as a working file
    svo2 = tmp_path / "rec2.svo2"; svo2.write_bytes(b"x")
    rf2 = rs.ReviewFile.create(svo2, "c.yml", "NEURAL_PLUS", META, tmp_path / "annotator")
    rf2.set(5, rs.new_record("confirmed", "model", [(fish(0), 0.9)]))
    rf2.save()
    assert sorted(s.recording for s in fd.discover_sources(root, log=lambda m: None)) == ["rec", "rec2"]
    # the annotator's side files in the same folder (the model scan, the exported needs-VR list) are not working files
    (tmp_path / "annotator" / "rec2.needs_vr.json").write_text('{"svo": "x", "frames": []}')
    (tmp_path / "annotator" / "rec2.scan.json").write_text('{"frames": []}')
    assert sorted(s.recording for s in fd.discover_sources(root, log=lambda m: None)) == ["rec", "rec2"]


# ---- the drawing and dragging maths -----------------------------------------------------------------------------------------
from atlantic_salmon_cv import annot_view as av  # noqa: E402

KK = [999.0, 999.0, 550.0, 350.0]


def test_rgb_view_round_trip_and_zoom():
    F = fish(0, 700)
    uv = av.project(F, KK)
    view = av.rgb_view(uv, 1280, 720, 800, 450, zoom=True)
    s = av.to_screen_rgb(uv, view)
    assert (s >= 0).all() and (s[:, 0] < 800).all() and (s[:, 1] < 450).all()             # the whole fish is inside the panel
    assert np.allclose(av.from_screen_rgb(s, view), uv)
    full = av.rgb_view(None, 1280, 720, 800, 450, zoom=False)
    assert np.isclose(full[2], 800 / 1280) and np.allclose(full[:2], [0, 0], atol=1e-9)
    img = av.rgb_panel(np.full((720, 1280, 3), 200, np.uint8), view, 800, 450)
    assert img.shape == (450, 800, 3)


def test_dragging_in_each_view():
    P = np.array([100.0, 50.0, 800.0])
    moved = av.drag_rgb(P, av.project(P, KK) + [30, -20], KK)
    assert moved[2] == 800 and np.allclose(av.project(moved, KK), av.project(P, KK) + [30, -20])      # same depth, new pixel
    free = av.drag_topdown(P, 150.0, 900.0, KK, depth_only=False)
    assert np.allclose(free, [150, 50, 900])                                                           # x and z follow the mouse, y stays
    ray = av.drag_topdown(P, 999.0, 1000.0, KK, depth_only=True)
    assert np.allclose(av.project(ray, KK), av.project(P, KK)) and ray[2] == 1000                       # same pixel, new distance
    assert av.drag_topdown(P, 0, -50, KK, False)[2] >= 100


def test_topdown_view_maps_points_and_renders_the_highest_point():
    F = fish(0, 700)
    win = av.topdown_view(F, 800, 450, zoom=True)
    s = av.to_screen_td(F, win, 800, 450)
    assert (s[:, 0] > 0).all() and (s[:, 0] < 800).all() and (s[:, 1] > 0).all() and (s[:, 1] < 450).all()
    assert np.allclose(av.from_screen_td(s[3], win, 800, 450), F[3][[0, 2]])
    assert s[0, 0] < s[-1, 0]                                                                         # head on the left, tail on the right
    here = av.to_screen_td([[F[2][0], 0, F[2][2]]], win, 800, 450)[0].round().astype(int)
    pts = np.array([[F[2][0], 100, F[2][2]], [F[2][0], -20, F[2][2]]], np.float32)                   # two points in one column: y = -20 is higher
    cols = np.array([[255, 0, 0], [0, 255, 0]], np.uint8)
    img = av.render_topdown(pts, cols, win, 800, 450)
    assert tuple(img[here[1], here[0]]) == (0, 255, 0)
    far = av.render_topdown(pts, cols, dict(win, y0=50.0, y1=500.0), 800, 450)                         # the height band keeps only the lower one
    assert tuple(far[here[1], here[0]]) == (255, 0, 0)


def test_nearest_keypoint_and_strip():
    S = [np.array([[10.0, 10], [100, 100]] + [[500, 500]] * 4), np.array([[200.0, 200]] + [[600, 600]] * 5)]
    assert av.nearest_keypoint(S, np.array([103.0, 98.0])) == (0, 1) and av.nearest_keypoint(S, np.array([203.0, 205.0])) == (1, 0)
    assert av.nearest_keypoint(S, np.array([300.0, 300.0])) is None
    img = av.strip_image(["unreviewed", "confirmed", "empty", "needs_vr"], 1, 400, 26)
    assert tuple(img[12, 50]) == av.STATE_RGB["unreviewed"] and tuple(img[12, 350]) == av.STATE_RGB["needs_vr"] and tuple(img[12, 100]) == (255, 255, 255)
    assert av.pos_from_x(399, 4, 400) == 3 and av.pos_from_x(0, 4, 400) == 0 and av.pos_from_x(0, 0, 400) == 0
