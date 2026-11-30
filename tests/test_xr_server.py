"""Engine, frame format and HTTP(S) server of the WebXR point cloud viewer, with a fake reader (no ZED SDK needed)."""

import http.client
import json
import ssl
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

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
def engine():
    FakeReader.opened = []
    e = Engine(reader_factory=FakeReader)
    e.configure(Settings(svo=Path("fake.svo2"), stride=2))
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
