"""Engine, frame format and HTTP(S) server of the WebXR point cloud viewer, with a fake reader (no ZED SDK needed)."""

import http.client
import json
import ssl
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from atlantic_salmon_cv.annotations import SessionError
from atlantic_salmon_cv.xr_server import Engine, Settings, XrServer, decode_cloud, encode_cloud, ensure_certificate, _find_openssl
from atlantic_salmon_cv.zed_io import CorruptedFrame

W, H = 64, 48


class FakeReader:
    opened: list = []

    def __init__(self, settings: Settings):
        self.settings = settings
        self.width, self.height, self.fps, self.num_frames = W, H, 30.0, 100
        self.closed = False
        FakeReader.opened.append(settings)

    def calibration(self) -> dict:
        return {"rectified": {"left": {"fx": 700.0, "fy": 700.0, "cx": 32.0, "cy": 24.0}, "baseline_mm": 63.1}}

    def _check(self, idx: int) -> None:
        if idx == 13:
            raise CorruptedFrame("frame 13 is corrupted in the recording")

    def read(self, idx: int):
        self._check(idx)
        img = np.full((H, W, 3), (10, 20, 30), np.uint8)             # BGR
        return img, img

    def read_xyz(self, idx: int) -> np.ndarray:
        xyz = np.zeros((H, W, 3), np.float32)
        xyz[..., 0] = np.linspace(-300, 300, W)[None, :]
        xyz[..., 1] = np.linspace(-200, 200, H)[:, None]
        xyz[..., 2] = 800.0 + idx
        xyz[0, 0] = np.nan                                           # a pixel without depth
        return xyz

    def close(self) -> None:
        self.closed = True


def wait_for(engine: Engine, state: str, timeout: float = 5.0) -> None:
    t0 = time.time()
    while engine.state != state:
        assert time.time() - t0 < timeout, f"engine stuck in {engine.state}: {engine.message}"
        time.sleep(0.01)


@pytest.fixture
def engine(tmp_path):
    FakeReader.opened = []
    e = Engine(reader_factory=FakeReader, annotation_root=tmp_path / "annotations")
    e.configure(Settings(svo=Path("fake.svo2"), stride=2, skip_s=1 / 3, prefetch=2))
    e.start()
    wait_for(e, "ready")
    yield e
    e.stop()


def test_cloud_roundtrip():
    pts = np.array([[0.1234, -0.5, 1.0], [2.0, 3.0, 4.0]], np.float32)
    rgb = np.array([[1, 2, 3], [250, 251, 252]], np.uint8)
    mm, rgb2, idx, ver = decode_cloud(encode_cloud(pts, rgb, 42, 7))
    assert (idx, ver) == (42, 7)
    assert np.allclose(mm / 1000.0, pts, atol=0.0006)                # millimetre rounding
    assert (rgb2 == rgb).all()


def test_frame_content_and_cache(engine):
    code, body = engine.get_frame(5)
    assert code == 200
    mm, rgb, idx, ver = decode_cloud(body)
    assert idx == 5 and ver == engine.version
    assert len(mm) == (H // 2) * (W // 2) - 1                        # stride 2, the NaN pixel (0,0) dropped
    assert (mm[:, 2] == 805).all()                                   # z = 800 + idx, mm
    assert tuple(rgb[0]) == (30, 20, 10)                             # BGR image -> RGB
    served = engine.served
    assert engine.get_frame(5)[1] is body or engine.get_frame(5)[1] == body
    assert engine.served == served                                   # second request came from the cache


def test_errors(engine):
    assert engine.get_frame(13)[0] == 422                            # corrupted frame
    assert engine.get_frame(100)[0] == 404 and engine.get_frame(-1)[0] == 404


def test_depth_filter_and_info(engine):
    info = engine.info()
    assert info["state"] == "ready" and info["num_frames"] == 100 and info["K"]["fx"] == 700.0
    assert (info["frame_lo"], info["frame_hi"]) == (0, 99)
    engine.configure(replace(engine.settings, frame_lo=10, frame_hi=20, max_mm=815.0))
    info2 = engine.info()
    assert info2["version"] == info["version"] + 1 and (info2["frame_lo"], info2["frame_hi"]) == (10, 20)
    assert len(FakeReader.opened) == 1                               # light change: reader not reopened
    mm, _, _, _ = decode_cloud(engine.get_frame(30)[1])              # z = 830 > 815: everything filtered out
    assert len(mm) == 0


def test_reader_reopens_on_recording_change(engine):
    engine.configure(replace(engine.settings, svo=Path("other.svo2")))
    assert engine.state == "opening" and engine.get_frame(1)[0] == 503
    wait_for(engine, "ready")
    assert len(FakeReader.opened) == 2 and FakeReader.opened[1].svo.name == "other.svo2"


def test_open_error_is_reported():
    def broken(_s):
        raise RuntimeError("INVALID CALIBRATION FILE")
    e = Engine(reader_factory=broken)
    e.configure(Settings(svo=Path("x.svo2")))
    e.start()
    wait_for(e, "error")
    assert "INVALID CALIBRATION FILE" in e.message and e.get_frame(0)[0] == 503
    e.stop()


def test_missing_pyzed_is_reported_not_hung():
    def no_sdk(_s):
        raise SystemExit("pyzed is not installed in this environment.")     # what zed_io._import_sl raises
    e = Engine(reader_factory=no_sdk)
    e.configure(Settings(svo=Path("x.svo2")))
    e.start()
    wait_for(e, "error")
    assert "pyzed is not installed" in e.message
    e.stop()


def wait_cached(engine: Engine, frames, timeout: float = 5.0) -> None:
    t0 = time.time()
    while not set(frames) <= set(engine._cache):
        assert time.time() - t0 < timeout, f"frames still missing from the cache: {sorted(set(frames) - set(engine._cache))}"
        time.sleep(0.01)


def test_prefetch_renders_neighbours_in_the_background(engine):
    assert engine.get_frame(50, prefetch=True)[0] == 200
    wait_cached(engine, [51, 60, 49, 40, 52, 48])                    # +1, +N, -1, -N, then +-2 (k=2, N=10)
    assert 53 not in engine._cache and 47 not in engine._cache       # beyond k
    served = engine.served
    assert engine.get_frame(51)[0] == 200 and engine.served == served    # a prefetched frame is a cache hit


def test_prefetch_order_and_bounds(engine):
    with engine._lock:
        engine._plan_prefetch_locked(1)
        assert engine._prefetch == [2, 11, 0, 3]                     # -1 -> 0 is valid, -N and -2 fall below the recording
        engine._plan_prefetch_locked(99)
        assert engine._prefetch == [98, 89, 97]                      # +1, +N, +2 are past the end


def test_no_prefetch_without_the_flag(engine):
    engine.get_frame(20)
    time.sleep(0.3)
    assert set(engine._cache) == {20}


def test_session_lifecycle_and_labels(engine):
    assert engine.session_summary()["active"] is False
    with pytest.raises(SessionError) as e:
        engine.get_labels(3)
    assert e.value.code == 409
    s = engine.start_session()
    assert s["active"] and s["name"] and s["labeled"] == []
    fish = [{"kps": [[1, 2, 800], [10, 2, 810.04], None, [40, 3, 830], None, [60, 3, 840]]}]
    engine.put_labels(5, {"fish": fish})
    engine.put_labels(6, {"status": "empty"})
    engine.put_labels(7, {"status": "empty", "fish": []})
    engine.put_labels(7, {})                                         # nothing and not empty: back to "never looked at"
    assert engine.session_summary()["labeled"] == [[5, 1], [6, 0]]
    rec = engine.get_labels(5)
    assert rec["status"] == "labeled" and rec["fish"][0]["kps"][1] == [10.0, 2.0, 810.0] and rec["K"]["fx"] == 700.0
    assert engine.get_labels(8) is None
    name = s["name"]
    engine.end_session()
    assert not engine.annotations.active
    again = engine.start_session(name)                               # resume keeps the labels
    assert again["labeled"] == [[5, 1], [6, 0]]
    doc = json.loads((engine.annotations.root / name / "labels.json").read_text())
    assert len(doc["sessions"]) == 2 and doc["sessions"][0]["end"] is not None and doc["meta"]["depth_mode"] == "NEURAL"
    assert doc["keypoints"] == ["snout tip", "head / gill cover", "front body", "rear body", "caudal peduncle", "tail fork"]


def test_session_with_other_keypoints_is_not_resumed(engine):
    name = engine.start_session()["name"]
    engine.end_session()
    path = engine.annotations.root / name / "labels.json"
    doc = json.loads(path.read_text())
    doc["keypoints"] = ["snout tip", "mid-body", "caudal peduncle", "tail fork"]
    path.write_text(json.dumps(doc))
    with pytest.raises(SessionError) as e:
        engine.start_session(name)
    assert e.value.code == 409 and not engine.annotations.active


def test_label_validation(engine):
    engine.start_session()
    for bad in ({"fish": [{"kps": [[0, 0, 1]] * 4}]},                # the old four keypoints
                {"fish": [{"kps": [[0, 0]] * 6}]},                   # not xyz
                {"fish": [{"kps": [[0, 0, float("nan")]] * 6}]},
                {"fish": [{"kps": [[0, 0, True]] * 6}]},
                {"fish": "x"}):
        with pytest.raises(SessionError) as e:
            engine.put_labels(1, bad)
        assert e.value.code == 400
    with pytest.raises(SessionError) as e:
        engine.put_labels(1000, {"status": "empty"})
    assert e.value.code == 404
    with pytest.raises(SessionError) as e:
        engine.start_session("../escape")
    assert e.value.code in (400, 409)                                # a session is already open, or the name is refused
    assert engine.session_summary()["labeled"] == []


def test_session_closes_when_the_depth_basis_changes(engine):
    engine.start_session()
    engine.configure(replace(engine.settings, stride=4))             # light change: session stays
    assert engine.annotations.active
    engine.configure(replace(engine.settings, depth_mode="ULTRA"))   # new depth: the 3D points would no longer match
    assert not engine.annotations.active
    wait_for(engine, "ready")


def test_resume_refused_on_other_calibration(engine):
    name = engine.start_session()["name"]
    engine.end_session()
    engine.configure(replace(engine.settings, calibration=Path("other.yml")))
    wait_for(engine, "ready")
    with pytest.raises(SessionError) as e:
        engine.start_session(name)
    assert e.value.code == 409 and "calibration" in str(e.value)


def test_session_over_http(engine, tmp_path):
    server = XrServer(engine)
    engine.stop()
    server.start(0, 0)
    try:
        wait_for(engine, "ready")
        conn = http.client.HTTPConnection("127.0.0.1", server.http_port, timeout=10)

        def call(method, path, body=None):
            conn.request(method, path, body=None if body is None else json.dumps(body), headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            data = r.read()
            return r.status, (json.loads(data) if r.getheader("Content-Type", "").startswith("application/json") else data.decode())

        assert call("GET", "/api/labels/1")[0] == 409                # no session yet
        assert call("PUT", "/api/labels/1", {"status": "empty"})[0] == 409
        code, s = call("POST", "/api/session/start")
        assert code == 200 and s["active"]
        assert call("POST", "/api/session/start")[0] == 409          # already open
        assert call("GET", "/api/labels/1")[0] == 404                # open, nothing there
        fish = [{"kps": [[i, 0, 800] for i in range(6)]}]
        assert call("PUT", "/api/labels/1", {"fish": fish})[0] == 200
        code, rec = call("GET", "/api/labels/1")
        assert code == 200 and rec["status"] == "labeled" and len(rec["fish"]) == 1
        assert call("PUT", "/api/labels/1", {"fish": [{"kps": []}]})[0] == 400
        conn.request("PUT", "/api/labels/1", body=b"{not json")
        r = conn.getresponse(); r.read()
        assert r.status == 400
        code, summary = call("GET", "/api/session")
        assert summary["labeled"] == [[1, 1]] and call("GET", "/api/info")[1]["session"] == s["name"]
        conn.request("GET", "/api/frame/40?prefetch=1")
        r = conn.getresponse(); r.read()
        assert r.status == 200
        wait_cached(engine, [41, 50])
        assert call("POST", "/api/session/end")[1]["active"] is False
    finally:
        server.stop()


@pytest.mark.skipif(_find_openssl() is None, reason="openssl not available")
def test_http_and_https(engine, tmp_path, monkeypatch):
    monkeypatch.setattr("atlantic_salmon_cv.xr_server.CERT_DIR", tmp_path)
    server = XrServer(engine)
    engine.stop()                                                    # XrServer.start() starts the engine itself
    server.start(0, 0)
    try:
        assert server.https_port and not server.warning, server.warning
        wait_for(engine, "ready")
        conn = http.client.HTTPConnection("127.0.0.1", server.http_port, timeout=10)
        conn.request("GET", "/api/info")
        r = conn.getresponse()
        assert r.status == 200 and json.loads(r.read())["state"] == "ready"
        conn.request("GET", "/api/frame/7")
        r = conn.getresponse()
        assert r.status == 200 and decode_cloud(r.read())[2] == 7    # keep-alive connection reused
        conn.request("GET", "/")
        r = conn.getresponse()
        assert r.status == 200 and "text/html" in r.getheader("Content-Type") and b"app.js" in r.read()
        conn.request("GET", "/app.js")
        r = conn.getresponse()
        assert "javascript" in r.getheader("Content-Type")           # Windows may map .js to text/plain; the page needs this
        r.read()
        conn.request("GET", "/..%2fatlantic_salmon_cv%2fxr_server.py")
        r = conn.getresponse()
        assert r.status == 404                                       # no escaping the web directory
        r.read()
        conn.request("GET", "/api/frame/abc")
        r = conn.getresponse()
        assert r.status == 400
        r.read()
        ctx = ssl.create_default_context(cafile=str(tmp_path / "cert.pem"))   # the certificate must name localhost / 127.0.0.1
        tls = http.client.HTTPSConnection("127.0.0.1", server.https_port, timeout=10, context=ctx)
        tls.request("GET", "/api/frame/3")
        r = tls.getresponse()
        assert r.status == 200 and decode_cloud(r.read())[2] == 3
        assert "127.0.0.1" in engine.clients()
    finally:
        server.stop()


@pytest.mark.skipif(_find_openssl() is None, reason="openssl not available")
def test_certificate_covers_lan_ips_and_is_reused(tmp_path, monkeypatch):
    monkeypatch.setattr("atlantic_salmon_cv.xr_server.CERT_DIR", tmp_path)
    cert, _ = ensure_certificate(["192.168.1.50"])
    stamp = cert.stat().st_mtime_ns
    assert ensure_certificate(["192.168.1.50"])[0].stat().st_mtime_ns == stamp   # unchanged hosts: reused
    ensure_certificate(["192.168.1.51"])
    assert cert.stat().st_mtime_ns != stamp                                      # new address: regenerated
