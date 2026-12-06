"""Serve a ZED recording as point clouds to a WebXR page (Meta Quest browser, or a desktop browser).

Pieces:
  Settings   what to serve (recording, calibration, depth mode, frame range, point filter, swap interval)
  Engine     owns the SDK reader on one worker thread; turns "frame i" into a binary point cloud; changing settings
             reopens the reader (recording / calibration / depth mode) or just invalidates the cache (the rest), and
             bumps `version` so connected pages notice and reload their info
  XrServer   plain HTTP (works as a secure context on the PC via http://localhost) and HTTPS with a self-signed
             certificate (needed by the Quest, which is another host); both serve the static page in scripts/xr_web
             and the API below

API:
  GET  /api/info              JSON: state, message, version, recording and frame range, rectified left K, swap interval,
                              jump size, open annotation session
  GET  /api/frame/<i>         binary point cloud of frame i; 503 while the engine is opening, 409 if settings changed
                              (reload info). ?prefetch=1 also queues the neighbouring frames (see Engine._plan_prefetch_locked)
  GET  /api/session           annotation session summary: active, name, [[frame, n_fish], ...] of the labeled frames
  POST /api/session/start     open a new session (or resume the one chosen in the GUI / {"name": ...}); POST /api/session/end
  GET  /api/labels/<i>        labels of frame i of the open session (404 if none)
  PUT  /api/labels/<i>        {"status": "empty"} or {"fish": [{"kps": [[x,y,z]|null, x6]}]} (mm, ZED frame); the labels
                              file format is in annotations.py

Frame binary layout (little endian):
  16 bytes   magic b"PCL1", uint32 n_points, uint32 frame_index, uint32 version
  n*3 int16  x, y, z in millimetres, ZED left-camera frame (x right, y down, z forward)
  n*3 uint8  r, g, b
"""

import datetime
import json
import logging
import mimetypes
import queue
import shutil
import socket
import socketserver
import ssl
import struct
import subprocess
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

from atlantic_salmon_cv.annotations import AnnotationStore, SessionError
from atlantic_salmon_cv.paths import OUTPUTS_DIR
from atlantic_salmon_cv.pointcloud import build_cloud
from atlantic_salmon_cv.zed_io import CorruptedFrame, SvoReader

log = logging.getLogger("xr")      # the GUI script sends this to stdout; silent if nobody configures logging

WEB_DIR = Path(__file__).resolve().parents[1] / "xr_web"
CERT_DIR = OUTPUTS_DIR / "xr_server"
MAGIC = b"PCL1"
CACHE_SIZE = 40                             # about 2 MB per frame at stride 2
FRAME_TIMEOUT_S = 600.0
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".json": "application/json", ".svg": "image/svg+xml"}


@dataclass(frozen=True)
class Settings:
    svo: Path | None = None
    calibration: Path | None = None         # OpenCV YAML; None = factory
    depth_mode: str = "NEURAL"
    frame_lo: int = 0
    frame_hi: int = -1                      # -1 = last frame
    stride: int = 2                         # keep every n-th pixel
    min_mm: float = 200.0
    max_mm: float = 3000.0
    interval_s: float = 7.0                 # how long a page shows a frame before swapping
    skip_s: float = 1.0                     # annotation: seconds the "jump" input moves by
    prefetch: int = 2                       # annotation: frames either side of the current one to render in the background (k)

    def reader_key(self) -> tuple:
        """The settings that need the SDK reader reopened when they change."""
        return (self.svo, self.calibration, self.depth_mode)


def _default_factory(s: Settings):
    return SvoReader(s.svo, depth_mode=s.depth_mode, calibration_file=s.calibration)


def encode_cloud(pts_m: np.ndarray, rgb: np.ndarray, idx: int, version: int) -> bytes:
    """Pack points (metres, float32 (n,3)) and colours (uint8 (n,3)) into the frame layout above."""
    mm = np.clip(np.rint(pts_m * 1000.0), -32768, 32767).astype("<i2")
    return struct.pack("<4sIII", MAGIC, len(mm), idx, version) + mm.tobytes() + np.ascontiguousarray(rgb, np.uint8).tobytes()


def decode_cloud(data: bytes) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Inverse of encode_cloud: (points in mm int16 (n,3), rgb (n,3), frame index, version)."""
    magic, n, idx, version = struct.unpack_from("<4sIII", data, 0)
    if magic != MAGIC:
        raise ValueError("not a point cloud frame")
    mm = np.frombuffer(data, "<i2", n * 3, 16).reshape(n, 3)
    rgb = np.frombuffer(data, np.uint8, n * 3, 16 + n * 6).reshape(n, 3)
    return mm, rgb, idx, version


class Engine:
    """Settings + the SDK reader (owned by one worker thread) + a small frame cache."""

    def __init__(self, reader_factory=None, annotation_root: Path | None = None):
        self._factory = reader_factory or _default_factory
        self.annotations = AnnotationStore(annotation_root)
        self.resume_name: str | None = None     # session the next "start" resumes (chosen in the GUI); None = a new one
        self._prefetch: list[int] = []          # frames to render when no page is waiting, most wanted first
        self._bad: set[int] = set()             # frames that failed to decode, not retried by prefetch
        self._lock = threading.RLock()
        self._settings = Settings()
        self._wanted_key: tuple | None = None
        self._reader_info: dict | None = None
        self._info: dict | None = None
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._clients: dict[str, float] = {}
        self.version = 0
        self.state = "stopped"              # stopped | idle | opening | ready | error
        self.message = "server not started"
        self.served = 0
        self.last: dict | None = None       # last frame served: idx, points, secs

    # ---- settings / lifecycle -------------------------------------------------------------------------------------
    @property
    def settings(self) -> Settings:
        return self._settings

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            self._thread = threading.Thread(target=self._loop, daemon=True, name="xr-engine")
            self._thread.start()
            log.info("engine: worker thread started")
            self._wanted_key = None
            self._open_locked()

    def stop(self) -> None:
        thread = self._thread
        if thread is None:
            return
        log.info("engine: stopping (waiting for the worker to close the reader)")
        if self.annotations.active:
            self.annotations.end()
        self._jobs.put(("stop",))
        thread.join(timeout=120)
        log.info("engine: stopped")
        with self._lock:
            self._thread = None
            self._wanted_key = None
            self._reader_info = self._info = None
            self._cache.clear()
            self.state, self.message = "stopped", "server not started"

    def configure(self, new: Settings) -> None:
        """Apply new settings. A different recording / calibration / depth mode reopens the reader; anything else only
        invalidates cached frames. Either way `version` changes so pages reload /api/info."""
        with self._lock:
            old = self._settings
            self._settings = new
            self.version += 1
            self._cache.clear()
            self._prefetch = []
            self._bad.clear()
            changed = {k: getattr(new, k) for k in new.__dataclass_fields__ if getattr(new, k) != getattr(old, k)}
            if self.annotations.active and new.reader_key() != old.reader_key():
                log.warning("annotation: the recording, calibration or depth mode changed, so session %s is closed "
                            "(its 3D points belong to the old settings)", self.annotations.name)
                self.annotations.end()
            if changed:
                log.info("settings changed -> version %d: %s", self.version,
                         ", ".join(f"{k}={v.name if isinstance(v, Path) else v}" for k, v in changed.items()))
            if self._thread is None:
                return
            if new.reader_key() != self._wanted_key:
                self._open_locked()
            elif self._reader_info is not None:
                self._info = self._make_info_locked()

    def _open_locked(self) -> None:
        s = self._settings
        self._wanted_key = s.reader_key()
        self._reader_info = self._info = None
        if s.svo is None:
            self.state, self.message = "idle", "choose a recording"
            log.info("engine: no recording chosen yet, nothing to open")
            return
        log.info("engine: queueing open of %s (calibration: %s, depth: %s)", s.svo.name,
                 s.calibration.name if s.calibration else "factory", s.depth_mode)
        self.state = "opening"
        self.message = f"opening {s.svo.name} with {s.depth_mode} depth (the first NEURAL run can take minutes)..."
        self._jobs.put(("open", s, self._wanted_key))

    def _make_info_locked(self) -> dict:
        s, r = self._settings, self._reader_info
        hi = r["num_frames"] - 1 if s.frame_hi < 0 else min(s.frame_hi, r["num_frames"] - 1)
        lo = min(max(0, s.frame_lo), hi)
        return {"svo": s.svo.name, "calibration": s.calibration.name if s.calibration else "factory", "depth_mode": s.depth_mode,
                "width": r["width"], "height": r["height"], "fps": r["fps"], "num_frames": r["num_frames"],
                "frame_lo": lo, "frame_hi": hi, "stride": s.stride, "min_mm": s.min_mm, "max_mm": s.max_mm,
                "interval_s": s.interval_s, "skip": max(1, round(s.skip_s * r["fps"])), "prefetch": s.prefetch, "K": r["K"],
                "baseline_mm": r["baseline_mm"]}

    def info(self) -> dict:
        with self._lock:
            out = {"state": self.state, "message": self.message, "version": self.version, "session": self.annotations.name}
            if self.state == "ready" and self._info is not None:
                out.update(self._info)
            return out

    # ---- annotation sessions ---------------------------------------------------------------------------------------------
    def start_session(self, name: str | None = None) -> dict:
        with self._lock:
            if self.state != "ready" or self._reader_info is None:
                raise SessionError(503, f"cannot start a session yet: {self.message}")
            s, r = self._settings, self._reader_info
            meta = {"svo": str(s.svo), "calibration": str(s.calibration) if s.calibration else "factory", "depth_mode": s.depth_mode,
                    "width": r["width"], "height": r["height"], "fps": r["fps"], "num_frames": r["num_frames"], "K": r["K"],
                    "baseline_mm": r["baseline_mm"],
                    "units": "mm, ZED rectified left camera frame: x right, y down, z forward"}
            out = self.annotations.start(meta, name or self.resume_name)
            self.resume_name = None
            return out

    def end_session(self) -> dict:
        return self.annotations.end()

    def session_summary(self) -> dict:
        return self.annotations.summary()

    def get_labels(self, idx: int) -> dict | None:
        return self.annotations.get(idx)

    def put_labels(self, idx: int, body: dict) -> dict:
        with self._lock:
            if self._reader_info is None:
                raise SessionError(503, self.message)
            if not 0 <= idx < self._reader_info["num_frames"]:
                raise SessionError(404, f"frame {idx} is outside the recording")
            return self.annotations.put(idx, body, self._reader_info["K"])

    # ---- clients / stats ----------------------------------------------------------------------------------------------
    def touch(self, ip: str) -> None:
        with self._lock:
            self._clients[ip] = time.time()

    def clients(self, window_s: float = 30.0) -> list[str]:
        with self._lock:
            now = time.time()
            return sorted(ip for ip, t in self._clients.items() if now - t <= window_s)

    # ---- frames --------------------------------------------------------------------------------------------------------
    def _plan_prefetch_locked(self, idx: int) -> None:
        """Frames to render in the background while the page shows `idx`: the next frame and the +N jump first (the moves
        you make most), then -1 and -N, then idx +/- 2..k. Pages' own requests always go first; these only fill idle time."""
        s, info = self._settings, self._info
        n, k = info["skip"], max(0, s.prefetch)
        order = [idx + 1, idx + n, idx - 1, idx - n]
        for d in range(2, k + 1):
            order += [idx + d, idx - d]
        if k == 0:
            order = []
        seen: set[int] = {idx}
        plan = []
        for j in order:
            if info["frame_lo"] <= j <= info["frame_hi"] and j not in seen and j not in self._cache and j not in self._bad:
                seen.add(j)
                plan.append(j)
        self._prefetch = plan

    def _next_prefetch(self) -> tuple[int, int] | None:
        with self._lock:
            if self.state != "ready":
                return None
            while self._prefetch:
                idx = self._prefetch.pop(0)
                if idx not in self._cache:
                    return idx, self.version
            return None

    def get_frame(self, idx: int, timeout: float = FRAME_TIMEOUT_S, prefetch: bool = False) -> tuple[int, bytes | str]:
        """(HTTP status, body): 200 with the binary frame, otherwise a text message. prefetch=True also plans the
        neighbouring frames for the worker's idle time."""
        with self._lock:
            if self.state != "ready" or self._info is None:
                return 503, self.message
            if not 0 <= idx < self._info["num_frames"]:
                return 404, f"frame {idx} is outside 0..{self._info['num_frames'] - 1}"
            if prefetch:
                self._plan_prefetch_locked(idx)
            hit = self._cache.get(idx)
            if hit is not None:
                self._cache.move_to_end(idx)
                return 200, hit
            version = self.version
        box = {"event": threading.Event(), "queued": time.time()}
        self._jobs.put(("frame", idx, version, box))
        if not box["event"].wait(timeout):
            log.warning("frame %d: no result after %.0f s", idx, timeout)
            return 504, "depth timed out"
        return box["result"]

    def _render(self, reader, idx: int, version: int, queued: float, prefetch: bool = False) -> tuple[int, bytes | str]:
        with self._lock:
            if version != self.version:
                log.info("frame %d: dropped, settings changed since the request (version %d -> %d)", idx, version, self.version)
                return 409, "settings changed; reload /api/info"
            if reader is None or self.state != "ready":
                return 503, self.message
            s = self._settings
        t0 = time.time()
        try:
            rect, _ = reader.read(idx)             # seek + decode + rectify (+ depth, computed lazily by the SDK)
            t1 = time.time()
            xyz = reader.read_xyz(idx)
        except CorruptedFrame as e:
            log.warning("frame %d: %s", idx, e)
            with self._lock:
                self._bad.add(idx)
            return 422, str(e)
        except Exception as e:
            log.error("frame %d: depth failed: %s: %s", idx, type(e).__name__, e)
            with self._lock:
                self._bad.add(idx)
            return 500, f"depth failed at frame {idx}: {type(e).__name__}: {e}"
        t2 = time.time()
        pts, rgb = build_cloud(xyz, rect, min_mm=s.min_mm, max_mm=s.max_mm, stride=s.stride)
        data = encode_cloud(pts, rgb, idx, version)
        t3 = time.time()
        with self._lock:
            if version == self.version:
                self._cache[idx] = data
                if len(self._cache) > CACHE_SIZE:
                    self._cache.popitem(last=False)
            if not prefetch:
                self.served += 1
                self.last = {"idx": idx, "points": len(pts), "secs": t3 - t0, "bytes": len(data)}
        log.info("%s %d: %s points, %.0f KB | waited %.2fs in queue, seek+decode %.2fs, depth %.2fs, cloud+encode %.2fs",
                 "prefetch" if prefetch else "frame", idx, f"{len(pts):,}", len(data) / 1024, t0 - queued, t1 - t0, t2 - t1, t3 - t2)
        return 200, data

    def _loop(self) -> None:
        reader = None
        try:
            while True:
                try:
                    job = self._jobs.get(timeout=0.05 if self._prefetch else None)
                except queue.Empty:                     # nobody is waiting: render the next wanted neighbour frame
                    wanted = self._next_prefetch()
                    if wanted is not None and reader is not None:
                        self._render(reader, wanted[0], wanted[1], time.time(), prefetch=True)
                    continue
                kind = job[0]
                if kind == "stop":
                    break
                if kind == "open":
                    _, s, key = job
                    with self._lock:
                        if key != self._wanted_key:
                            log.info("engine: open of %s skipped, a newer settings change replaced it", s.svo.name)
                            continue                # superseded by a newer settings change
                    if reader is not None:
                        log.info("engine: closing the previous reader")
                        reader.close()
                        reader = None
                    t0 = time.time()
                    log.info("engine: opening %s with %s depth. The SDK opens the depth engine inside this call; the first "
                             "NEURAL run on a machine optimises the model for the GPU and can take minutes (watch for the "
                             "SDK's own [Init]/[Depth] lines above/below)", s.svo.name, s.depth_mode)
                    opened = threading.Event()

                    def heartbeat(name=s.svo.name, t_start=t0) -> None:
                        while not opened.wait(10):
                            log.info("engine: still opening %s... %.0f s so far (inside the SDK's Camera.open)", name, time.time() - t_start)
                    threading.Thread(target=heartbeat, daemon=True, name="xr-open-heartbeat").start()
                    try:
                        reader = self._factory(s)
                        opened.set()
                        log.info("engine: reader open after %.1f s (%dx%d, %.0f fps, %d frames); reading calibration",
                                 time.time() - t0, reader.width, reader.height, reader.fps, reader.num_frames)
                        cal = reader.calibration()["rectified"]
                        info = {"width": reader.width, "height": reader.height, "fps": reader.fps,
                                "num_frames": reader.num_frames, "baseline_mm": cal["baseline_mm"],
                                "K": {k: cal["left"][k] for k in ("fx", "fy", "cx", "cy")}}
                    except (Exception, SystemExit) as e:        # zed_io raises SystemExit when pyzed is not installed
                        opened.set()
                        reader = None
                        log.error("engine: could not open after %.1f s: %s: %s", time.time() - t0, type(e).__name__, e, exc_info=True)
                        with self._lock:
                            if key == self._wanted_key:
                                self.state, self.message = "error", f"could not open: {e}"
                        continue
                    with self._lock:
                        if key == self._wanted_key:
                            self._reader_info = info
                            self._info = self._make_info_locked()
                            self.state = "ready"
                            self.message = f"{s.depth_mode} engine open (took {time.time() - t0:.0f} s)"
                            log.info("engine: ready. rectified fx=%.1f baseline=%.2f mm, frames %d..%d", info["K"]["fx"],
                                     info["baseline_mm"], self._info["frame_lo"], self._info["frame_hi"])
                elif kind == "frame":
                    _, idx, version, box = job
                    with self._lock:
                        hit = self._cache.get(idx) if version == self.version else None     # prefetch may have rendered it meanwhile
                    box["result"] = (200, hit) if hit is not None else self._render(reader, idx, version, box["queued"])
                    box["event"].set()
        finally:
            if reader is not None:
                reader.close()


# ---- HTTP(S) ---------------------------------------------------------------------------------------------------------
def make_handler(engine: Engine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args) -> None:
            pass

        def setup(self) -> None:
            if isinstance(self.request, ssl.SSLSocket):         # handshake here, on the connection's own thread
                self.request.settimeout(15)
                self.request.do_handshake()
                self.request.settimeout(None)
            super().setup()

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self._code, self._size = code, len(body)
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass                                             # the page gave up on this request

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def do_PUT(self) -> None:
            self._dispatch("PUT")

        def _dispatch(self, method: str) -> None:
            t0 = time.time()
            self._code, self._size = 0, 0
            try:
                self._route(method)
            except SessionError as e:
                self._send(e.code, str(e).encode(), "text/plain; charset=utf-8")
            finally:
                scheme = "https" if isinstance(self.request, ssl.SSLSocket) else "http"
                log.info("%s %s %s %s -> %d, %.0f KB, %.2fs", scheme, self.client_address[0], method, unquote(self.path), self._code,
                         self._size / 1024, time.time() - t0)

        def _json_body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1 << 20:
                self.close_connection = True
                raise SessionError(413, "body too large")
            raw = self.rfile.read(n) if n else b""
            try:
                return json.loads(raw) if raw else {}
            except ValueError:
                raise SessionError(400, "body is not valid JSON")

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _route(self, method: str) -> None:
            parsed = urlsplit(self.path)
            path = unquote(parsed.path)
            engine.touch(self.client_address[0])
            if path.startswith("/api/"):
                return self._route_api(method, path, parsed.query)
            if method != "GET":
                return self._send(405, b"method not allowed", "text/plain")
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            file = (WEB_DIR / rel).resolve()
            if not file.is_relative_to(WEB_DIR.resolve()) or not file.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = MIME.get(file.suffix.lower()) or mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            self._send(200, file.read_bytes(), ctype)

        def _route_api(self, method: str, path: str, query: str) -> None:
            if method == "GET" and path == "/api/info":
                return self._json(engine.info())
            if method == "GET" and path.startswith("/api/frame/"):
                try:
                    idx = int(path.rsplit("/", 1)[1])
                except ValueError:
                    return self._send(400, b"bad frame index", "text/plain")
                code, body = engine.get_frame(idx, prefetch="prefetch=1" in query.split("&"))
                if code == 200:
                    return self._send(200, body, "application/octet-stream")
                return self._send(code, str(body).encode(), "text/plain; charset=utf-8")
            if method == "GET" and path == "/api/session":
                return self._json(engine.session_summary())
            if method == "POST" and path == "/api/session/start":
                name = self._json_body().get("name")
                return self._json(engine.start_session(name if isinstance(name, str) and name else None))
            if method == "POST" and path == "/api/session/end":
                return self._json(engine.end_session())
            if path.startswith("/api/labels/") and method in ("GET", "PUT"):
                try:
                    idx = int(path.rsplit("/", 1)[1])
                except ValueError:
                    return self._send(400, b"bad frame index", "text/plain")
                if method == "GET":
                    rec = engine.get_labels(idx)
                    return self._send(404, b"no labels for this frame", "text/plain") if rec is None else self._json(rec)
                return self._json(engine.put_labels(idx, self._json_body()))
            self._send(404, b"unknown API call", "text/plain")

    return Handler


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, tls: ssl.SSLContext | None = None):
        super().__init__(addr, handler)
        self._tls = tls

    def server_bind(self) -> None:
        # HTTPServer.server_bind also calls socket.getfqdn(), a reverse DNS lookup that can stall startup for seconds
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[0], self.server_address[1]

    def get_request(self):
        sock, addr = self.socket.accept()
        if self._tls is not None:
            sock = self._tls.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
        return sock, addr

    def handle_error(self, request, client_address) -> None:      # failed handshakes and dropped connections are routine
        pass


def lan_ips() -> list[str]:
    """This machine's IPv4 addresses other than loopback, the one used for the default route first.
    The UDP connect sends nothing; it only makes the OS pick the outgoing interface (10.255.255.255 is a private address)."""
    ips: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ips.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            if info[4][0] not in ips:
                ips.append(info[4][0])
    except OSError:
        pass
    return [ip for ip in ips if not ip.startswith("127.") and not ip.startswith("169.254.")]


def _find_openssl() -> str | None:
    found = shutil.which("openssl")
    if found:
        return found
    for p in (r"C:\Program Files\Git\usr\bin\openssl.exe", r"C:\Program Files\Git\mingw64\bin\openssl.exe"):
        if Path(p).exists():
            return p
    return None


def ensure_certificate(ips: list[str]) -> tuple[Path, Path]:
    """A self-signed certificate valid for localhost, this host's name and its LAN IPs (regenerated when those change).
    The Quest browser shows a one-time warning for it; accept it. Uses the openssl command line (ships with Git)."""
    names = sorted({"localhost", socket.gethostname()})
    wanted = {"names": names, "ips": sorted(set(ips) | {"127.0.0.1"})}
    cert, key, meta = CERT_DIR / "cert.pem", CERT_DIR / "key.pem", CERT_DIR / "cert_hosts.json"
    if cert.exists() and key.exists() and meta.exists():
        try:
            saved = json.loads(meta.read_text())
            fresh = datetime.datetime.now() - datetime.datetime.fromtimestamp(cert.stat().st_mtime) < datetime.timedelta(days=300)
            if saved == wanted and fresh:
                return cert, key
        except (OSError, ValueError):
            pass
    exe = _find_openssl()
    if exe is None:
        raise RuntimeError("openssl not found (it ships with Git: C:\\Program Files\\Git\\usr\\bin\\openssl.exe). Install Git or put openssl on PATH.")
    log.info("https: generating a self-signed certificate for %s with %s", ", ".join(wanted["names"] + wanted["ips"]), exe)
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    san = ",".join([f"DNS:{n}" for n in wanted["names"]] + [f"IP:{ip}" for ip in wanted["ips"]])
    cmd = [exe, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256", "-days", "365", "-keyout", str(key), "-out", str(cert),
           "-subj", "/CN=zed-xr-server", "-addext", f"subjectAltName={san}", "-addext", "extendedKeyUsage=serverAuth"]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"openssl failed: {done.stderr.strip()[-300:]}")
    meta.write_text(json.dumps(wanted))
    return cert, key


class XrServer:
    """HTTP (port http_port) and HTTPS (port https_port) servers sharing one Engine. Port 0 picks a free port."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self._servers: list[_Server] = []
        self.http_port = self.https_port = 0
        self.urls: list[str] = []
        self.warning = ""

    @property
    def running(self) -> bool:
        return bool(self._servers)

    def start(self, http_port: int = 8000, https_port: int = 8443) -> None:
        if self.running:
            return
        t0 = time.time()
        handler = make_handler(self.engine)
        ips = lan_ips()
        log.info("server: LAN addresses %s (%.2f s)", ips or "none found", time.time() - t0)
        servers: list[_Server] = []
        try:
            servers.append(_Server(("0.0.0.0", http_port), handler))
            log.info("server: http listening on port %d", servers[0].server_address[1])
            try:
                t1 = time.time()
                cert, key = ensure_certificate(ips)
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.load_cert_chain(cert, key)
                servers.append(_Server(("0.0.0.0", https_port), handler, ctx))
                log.info("server: https listening on port %d (certificate step %.2f s)", servers[1].server_address[1], time.time() - t1)
                self.warning = ""
            except (RuntimeError, OSError, ssl.SSLError) as e:
                self.warning = f"HTTPS is off: {e}"
                log.error("server: %s", self.warning)
        except OSError as e:
            log.error("server: could not listen: %s", e)
            for s in servers:
                s.server_close()
            raise
        self._servers = servers
        self.http_port = servers[0].server_address[1]
        self.https_port = servers[1].server_address[1] if len(servers) > 1 else 0
        self.urls = [f"http://localhost:{self.http_port}/   (this PC)"]
        if self.https_port:
            self.urls += [f"https://{ip}:{self.https_port}/   (Quest / other devices on the LAN)" for ip in ips] \
                         + [f"https://localhost:{self.https_port}/"]
        for s in servers:
            threading.Thread(target=s.serve_forever, daemon=True, name="xr-http").start()
        for u in self.urls:
            log.info("server: open %s", u)
        log.info("server: up after %.2f s; starting the engine", time.time() - t0)
        self.engine.start()

    def stop(self) -> None:
        for s in self._servers:
            s.shutdown()
            s.server_close()
        self._servers = []
        self.urls = []
        self.engine.stop()
