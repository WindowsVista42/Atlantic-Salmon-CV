"""Run the fish skeleton model on a ZED recording: frame with the predicted skeletons on the left, colored point cloud with
the skeletons drawn on top on the right.

Usage:
    uv run --group train python scripts/fish_viewer.py [--weights outputs/fishnet/fishnet_main_3f.pt] [--svo rec.svo2]
                                                       [--calibration file.yml] [--depth-mode NEURAL_PLUS] [--frame N] [--config setup.json]

Works with any model size (the checkpoint says which backbone to build, e.g. the small ConvNeXt-Femto models from rgbd_ae_small.ipynb and
rgbd_ae_light_small.ipynb) and with both variants written by notebooks/fishnet_poc.ipynb: `1f` (current frame) and `3f` (current frame and the two before it;
the viewer reads the earlier frames from the recording itself). Checkpoints from the old 4-keypoint models still load.

Everything can also be loaded from the buttons. "Save config..." / "Load config..." (or --config) store and restore a whole
setup as JSON: weights, recording, calibration ("factory" or a file), depth mode, frame and the display controls. Relative
paths in a config are resolved against the config file's folder; explicit command-line options override the config. The checkpoint carries the model, the input size and the training
session's recording, calibration file and depth mode; those are the defaults, so for the same setup only --weights is needed.
Depth and the point cloud come from the SDK with the active calibration (use the one the model was trained with: the model
reads depth in mm and the camera matrix K comes from the same calibration). The first NEURAL depth run on a machine
optimizes the depth model for the GPU (minutes); later opens are fast.

Controls:
    Slider / Left, Right    step by "step" frames (Shift: ~1 s)        Space   play (as fast as depth + network run)
    Mouse wheel             over the 3D view: zoom; elsewhere: step frames
    Drag in the 3D view     left: rotate, right or middle: pan         R       reset the 3D view
The skeleton is drawn over the cloud (not hidden by it). The six points are coloured as in the annotation tool, head to tail:
red, orange, yellow, green, blue, purple (the legend under the views names them). Fork length is the straight snout-to-fork
distance; path length follows the keypoints.
"""

import argparse
import json
import queue
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import dearpygui.dearpygui as dpg
import numpy as np

from atlantic_salmon_cv.fish_model import KEYPOINTS, decode, fork_length_mm, infer, load_checkpoint, path_length_mm
from atlantic_salmon_cv.paths import DATA_DIR, OUTPUTS_DIR
from atlantic_salmon_cv.zed_io import SvoReader

CONFIG_DIR = OUTPUTS_DIR / "viewer_configs"
PANEL_W, PANEL_H = 720, 405
CACHE_FRAMES = 16
FACTORY = "factory"                       # user_calibration value: the SDK's factory calibration, not the checkpoint's file
KP_RGB = [(255, 64, 64), (255, 160, 48), (255, 238, 64), (64, 224, 96), (64, 160, 255), (192, 96, 255)]     # head to tail, same colours as the annotation tool
SKEL_RGB = (255, 230, 0)
BG = (18, 18, 22)


# ---- pure helpers (no GUI) ---------------------------------------------------------------------------------------------
def build_points(rgb_bgr: np.ndarray, depth_mm: np.ndarray, K, stride: int, zmax: float, zmin: float = 200.0):
    """Every `stride`-th pixel with valid depth in [zmin, zmax] -> (N, 3) float32 mm points (camera frame), (N, 3) uint8 RGB."""
    z = depth_mm[::stride, ::stride]
    v, u = np.mgrid[0:depth_mm.shape[0]:stride, 0:depth_mm.shape[1]:stride]
    ok = np.isfinite(z) & (z > zmin) & (z < zmax)
    fx, fy, cx, cy = (float(k) for k in K)
    zz = z[ok].astype(np.float64)
    pts = np.stack([(u[ok] - cx) * zz / fx, (v[ok] - cy) * zz / fy, zz], -1).astype(np.float32)
    return pts, np.ascontiguousarray(rgb_bgr[::stride, ::stride][ok][:, ::-1])


class Camera:
    """Orbit camera in the recording's camera frame (x right, y down, z forward, mm). yaw=pitch=0 sees what the ZED saw."""

    def __init__(self):
        self.reset(np.array([0.0, 0.0, 1000.0]))

    def reset(self, target):
        self.target = np.asarray(target, float)
        self.dist = max(1.6 * float(self.target[2]), 400.0)
        self.yaw, self.pitch = 0.35, 0.25

    def basis(self):
        cy, sy, cp, sp = np.cos(self.yaw), np.sin(self.yaw), np.cos(self.pitch), np.sin(self.pitch)
        f = np.array([sy * cp, sp, cy * cp])                  # forward; positive pitch = camera above, looking down
        r = np.cross(f, [0.0, -1.0, 0.0]); r /= np.linalg.norm(r)
        dn = np.cross(f, r)
        return r, dn, f, self.target - self.dist * f

    def rotate(self, dx, dy):
        self.yaw += dx * 0.008
        self.pitch = float(np.clip(self.pitch + dy * 0.008, -1.5, 1.5))

    def pan(self, dx, dy):
        r, dn, _, _ = self.basis()
        k = self.dist / (0.9 * PANEL_W)
        self.target = self.target - (dx * r + dy * dn) * k

    def zoom(self, notches):
        self.dist = float(np.clip(self.dist * 0.9 ** notches, 50.0, 30000.0))


def project_view(P: np.ndarray, cam: Camera, w: int, h: int):
    """(n, 3) mm -> (n, 2) pixels and camera-space depth."""
    r, dn, f, c = cam.basis()
    rel = np.asarray(P, float) - c
    zc = rel @ f
    focal = 0.9 * w
    zs = np.maximum(zc, 1e-3)
    return np.stack([w / 2 + focal * (rel @ r) / zs, h / 2 + focal * (rel @ dn) / zs], -1), zc


def render_scene(pts, cols, cam: Camera, w: int, h: int, psize: int, fish) -> np.ndarray:
    """Splat the cloud (nearest point wins) and draw the skeletons on top. -> (h, w, 3) uint8 RGB."""
    img = np.empty((h, w, 3), np.uint8)
    img[:] = BG
    if len(pts):
        uv, zc = project_view(pts, cam, w, h)
        ix, iy = np.round(uv[:, 0]).astype(np.int64), np.round(uv[:, 1]).astype(np.int64)
        keep = (zc > 30) & (ix > -3) & (ix < w + 3) & (iy > -3) & (iy < h + 3)
        ix, iy, zk, ck = ix[keep], iy[keep], zc[keep], cols[keep]
        if psize > 1:
            o = np.arange(psize) - (psize - 1) // 2
            dx, dy = np.meshgrid(o, o)
            ix = (ix[:, None] + dx.ravel()[None]).ravel(); iy = (iy[:, None] + dy.ravel()[None]).ravel()
            zk = np.repeat(zk, psize * psize); ck = np.repeat(ck, psize * psize, axis=0)
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        ix, iy, zk, ck = ix[ok], iy[ok], zk[ok], ck[ok]
        order = np.argsort(-zk)                                # far first, so near points overwrite
        img[iy[order], ix[order]] = ck[order]
    for P in fish:
        uv, zc = project_view(P, cam, w, h)
        if (zc <= 30).any():
            continue
        q = [tuple(int(round(c)) for c in p) for p in uv]
        for a, b in zip(q[:-1], q[1:]):
            cv2.line(img, a, b, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.line(img, a, b, SKEL_RGB, 3, cv2.LINE_AA)
        for p, c in zip(q, KP_RGB):
            cv2.circle(img, p, 7, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, p, 5, c, -1, cv2.LINE_AA)
    return img


def overlay_frame(rgb_bgr: np.ndarray, fish, K, idx: int, w: int, h: int) -> np.ndarray:
    """The recording's left frame with the predicted skeletons. -> (h, w, 3) uint8 RGB."""
    img = rgb_bgr.copy()
    fx, fy, cx, cy = (float(k) for k in K)
    sc = img.shape[1] / 1280
    for P, score in fish:
        q = [(int(round(fx * x / z + cx)), int(round(fy * y / z + cy))) for x, y, z in P]
        for a, b in zip(q[:-1], q[1:]):
            cv2.line(img, a, b, (0, 0, 0), round(7 * sc), cv2.LINE_AA)
            cv2.line(img, a, b, SKEL_RGB[::-1], round(4 * sc), cv2.LINE_AA)
        for p, c in zip(q, KP_RGB):
            cv2.circle(img, p, round(10 * sc), (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, p, round(7 * sc), c[::-1], -1, cv2.LINE_AA)
        label = f"{fork_length_mm(P) / 10:.1f} cm"
        org = (q[0][0] - round(30 * sc), q[0][1] - round(18 * sc))
        cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * sc, (0, 0, 0), round(5 * sc), cv2.LINE_AA)
        cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * sc, (255, 255, 255), round(2 * sc), cv2.LINE_AA)
    img = cv2.resize(img, (w, round(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), BG[::-1], np.uint8)
    out[: img.shape[0]] = img[:h]
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def to_texture(img_rgb: np.ndarray) -> np.ndarray:
    return (np.dstack([img_rgb, np.full(img_rgb.shape[:2], 255, np.uint8)]).astype(np.float32) / 255).ravel()


# ---- application -------------------------------------------------------------------------------------------------------
class App:
    def __init__(self, calibration: Path | None, depth_mode: str | None):
        self.user_calibration, self.user_depth_mode = calibration, depth_mode
        self.model, self.cfg = None, None
        self.weights_path: Path | None = None
        self.pending_svo: Path | None = None
        self.active_calib, self.active_mode = None, None
        self.svo: Path | None = None
        self.num_frames, self.fps = 0, 30.0
        self.idx = 0
        self.playing = False
        self.cam = Camera()
        self.cam_ready = False
        self.cache: OrderedDict[int, dict] = OrderedDict()
        self.cloud_key, self.cloud = None, (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8))
        self.fish: list = []
        self.dirty3d = False
        self.drag = None
        self.modal = False
        self.frames_drawn = 0
        # worker (owns the SvoReader and runs the model; the window thread never touches the reader)
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.open_req = None
        self.frame_req = None
        self.results: queue.Queue = queue.Queue()
        self.stop = False
        self.worker = threading.Thread(target=self._worker, daemon=True)
        self.worker.start()

    # ---- worker thread ----
    def _worker(self):
        reader = None
        decoded: OrderedDict[int, tuple] = OrderedDict()      # (rgb, depth) of recent frames: a temporal model re-reads the same history frames

        def get(idx):
            if idx not in decoded:
                decoded[idx] = (reader.read(idx)[0], reader.read_depth(idx))
                while len(decoded) > 8:
                    decoded.popitem(last=False)
            return decoded[idx]

        while not self.stop:
            with self.lock:
                job = None
                if self.open_req is not None:
                    job, self.open_req = ("open", self.open_req), None
                elif self.frame_req is not None and reader is not None:
                    job, self.frame_req = ("frame", self.frame_req), None
            if job is None:
                self.wake.wait(0.25)
                self.wake.clear()
                continue
            try:
                if job[0] == "open":
                    if reader is not None:
                        reader.close(); reader = None
                    decoded.clear()
                    path, calib, mode = job[1]
                    self.results.put(("status", f"opening {path.name} (depth mode {mode}; the first NEURAL run can take minutes)..."))
                    reader = SvoReader(path, calibration_file=calib, depth_mode=mode)
                    rk = reader.calibration()["rectified"]["left"]
                    self.results.put(("opened", dict(path=path, n=reader.num_frames, fps=reader.fps, w=reader.width, h=reader.height,
                                                     K=np.array([rk[k] for k in ("fx", "fy", "cx", "cy")], np.float64),
                                                     calib=calib, mode=mode)))
                else:
                    idx = job[1]
                    t0 = time.perf_counter()
                    rgb, depth = get(idx)
                    t1 = time.perf_counter()
                    rk = reader.calibration()["rectified"]["left"]
                    K = np.array([rk[k] for k in ("fx", "fy", "cx", "cy")], np.float64)
                    model, cfg = self.model, self.cfg
                    pred = None
                    if model is not None:
                        rgbs, depths = [rgb], [depth]
                        for k in range(1, cfg["arch"].get("frames", 1)):          # temporal model: the previous frames, oldest first
                            r_k, d_k = get(max(0, idx - cfg["input"].get("frame_gap", 1) * k))
                            rgbs.insert(0, r_k); depths.insert(0, d_k)
                        pred = infer(model, cfg, rgbs, depths, K)
                    self.results.put(("frame", idx, dict(rgb=rgb, depth=depth, K=K, pred=pred, t_read=t1 - t0,
                                                         t_net=time.perf_counter() - t1)))
            except BaseException as e:      # SystemExit too: the SDK import raises it when pyzed is missing
                if job[0] == "open":
                    reader = None
                self.results.put(("error", job[1] if job[0] == "frame" else None, f"{type(e).__name__}: {e}"))
        if reader is not None:
            reader.close()

    def request_open(self, path: Path):
        calib = self.user_calibration
        if calib == FACTORY:
            calib = None
        elif calib is None and self.cfg is not None:
            tr = self.cfg["train"]
            c = Path(str((tr["sources"][0] if tr.get("sources") else tr).get("calibration", "")))
            if c.is_file():
                calib = c
        tr = self.cfg["train"] if self.cfg else {}
        mode = self.user_depth_mode or (tr["sources"][0] if tr.get("sources") else tr).get("depth_mode") or "NEURAL"
        self.playing = False
        self.svo, self.cache = path, OrderedDict()
        self.cam_ready = False
        with self.lock:
            self.open_req, self.frame_req = (path, calib, mode), None
        self.wake.set()

    def request_frame(self, idx: int):
        with self.lock:
            self.frame_req = idx
        self.wake.set()

    # ---- loading ----
    def load_weights(self, path: Path):
        def run():
            try:
                self.results.put(("status", f"loading weights {path.name}..."))
                model, cfg = load_checkpoint(path)
                self.results.put(("model", model, cfg, path))
            except Exception as e:
                self.results.put(("status", f"could not load {path}: {type(e).__name__}: {e}"))
                self.results.put(("open_pending",))
        threading.Thread(target=run, daemon=True).start()

    # ---- config files ----
    def config_dict(self) -> dict:
        if self.svo is not None:
            calib = str(self.active_calib) if self.active_calib else "factory"
        else:
            calib = "factory" if self.user_calibration == FACTORY else (str(self.user_calibration) if self.user_calibration else None)
        return dict(
            weights=str(self.weights_path) if self.weights_path else None,
            svo=str(self.svo) if self.svo else None,
            calibration=calib,
            depth_mode=self.active_mode if self.svo is not None else self.user_depth_mode,
            frame=self.idx,
            threshold=dpg.get_value("thr"), cloud_stride=dpg.get_value("stride"), point_size=dpg.get_value("psize"),
            farthest_mm=dpg.get_value("zmax"), step=int(dpg.get_value("step")), show_predictions=dpg.get_value("show_pred"),
        )

    def apply_config(self, d: dict, base: Path):
        """Restore a setup. Missing files are reported and skipped; relative paths are relative to `base`."""
        def res(s):
            p = Path(s)
            return p if p.is_absolute() else (base / p).resolve()
        for key, tag, conv in (("threshold", "thr", float), ("cloud_stride", "stride", int), ("point_size", "psize", int),
                               ("farthest_mm", "zmax", int), ("show_predictions", "show_pred", bool)):
            if d.get(key) is not None:
                dpg.set_value(tag, conv(d[key]))
        if d.get("step") is not None:
            dpg.set_value("step", str(int(d["step"])))
        missing = []
        if "calibration" in d:
            c = d["calibration"]
            if c == "factory":
                self.user_calibration = FACTORY
            elif c:
                p = res(c)
                if p.is_file():
                    self.user_calibration = p
                else:
                    missing.append(f"calibration {p}")
        if d.get("depth_mode"):
            self.user_depth_mode = d["depth_mode"]
        self.idx = int(d.get("frame") or 0)
        weights = res(d["weights"]) if d.get("weights") else None
        svo = res(d["svo"]) if d.get("svo") else None
        if weights and not weights.is_file():
            missing.append(f"weights {weights}"); weights = None
        if svo and not svo.is_file():
            missing.append(f"recording {svo}"); svo = None
        self.playing = False
        if missing:
            self.set_status("config: not found, skipped: " + "; ".join(missing))
        if svo:
            self.svo, self.pending_svo = None, svo
        if weights:
            self.load_weights(weights)          # opens the pending recording once the model is in
        elif svo:
            self.open_pending()
        elif self.num_frames:
            self.show(self.idx)

    def open_pending(self):
        if self.svo is None and self.pending_svo:
            path, self.pending_svo = self.pending_svo, None
            self.request_open(path)

    def on_save_config(self, _s, app_data):
        self.modal = False
        p = self.chosen(app_data)
        if p.suffix.lower() != ".json":
            p = p.with_suffix(".json")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(self.config_dict(), indent=2), encoding="utf8")
            self.set_status(f"saved config {p}")
        except OSError as e:
            self.set_status(f"could not save {p}: {e}")

    def on_load_config(self, _s, app_data):
        self.modal = False
        p = self.chosen(app_data)
        try:
            d = json.loads(p.read_text(encoding="utf8"))
            if not isinstance(d, dict):
                raise ValueError("expected a JSON object")
        except (OSError, ValueError) as e:
            self.set_status(f"could not read config {p}: {e}")
            return
        self.apply_config(d, p.parent)

    def set_status(self, text: str):
        dpg.set_value("status", text)

    # ---- main thread: results ----
    def poll(self):
        while True:
            try:
                msg = self.results.get_nowait()
            except queue.Empty:
                return
            kind = msg[0]
            if kind == "status":
                self.set_status(msg[1])
            elif kind == "model":
                self.model, self.cfg = msg[1], msg[2]
                t = self.cfg["train"]
                srcs = t.get("sources") or [t]
                nf, gap = self.cfg["arch"].get("frames", 1), self.cfg["input"].get("frame_gap", 1)
                names = self.cfg.get("keypoints") or list(KEYPOINTS[: self.cfg["arch"]["nk"]])
                for i in range(len(KEYPOINTS)):                                  # legend follows the checkpoint (4-point models too)
                    if i < len(names):
                        dpg.set_value(f"kp{i}", f"* {names[i]}")
                    dpg.configure_item(f"kp{i}", show=i < len(names))
                dpg.set_value("weights_txt", f"weights: {msg[3].name}   |   {self.cfg['arch'].get('backbone', '?')} {sum(q.numel() for q in self.model.parameters()) / 1e6:.1f}M parameters, "
                                             f"input {self.cfg['input']['in_w']}x{self.cfg['input']['in_h']}, "
                                             f"{'1 frame' if nf == 1 else f'{nf} frames, {gap} apart'}, {self.cfg['arch']['nk']} keypoints, trained on "
                                             f"{len(srcs)} recording(s) ({srcs[0].get('depth_mode')}), saved {t.get('saved')}   |   device {self.model.device}")
                self.set_status("weights loaded")
                self.cache.clear()
                self.weights_path = msg[3]
                if self.svo is None and self.pending_svo:
                    self.open_pending()
                elif self.num_frames:
                    self.request_frame(self.idx)
            elif kind == "open_pending":
                self.open_pending()
            elif kind == "opened":
                i = msg[1]
                self.active_calib, self.active_mode = i["calib"], i["mode"]
                self.num_frames, self.fps, self.idx = i["n"], i["fps"], min(self.idx, i["n"] - 1)
                dpg.configure_item("slider", max_value=self.num_frames - 1, enabled=True)
                dpg.set_value("svo_txt", f"recording: {i['path'].name}   |   {i['w']}x{i['h']}, {i['fps']:g} fps, {i['n']} frames   |   depth {i['mode']}"
                                         f"   |   calibration {i['calib'].name if i['calib'] else 'factory'}")
                warn = ""
                if self.cfg is not None:
                    kt = (self.cfg["train"].get("sources") or [self.cfg["train"]])[0].get("K")
                    if kt:
                        k0 = np.array([kt[k] for k in ("fx", "fy", "cx", "cy")])
                        if np.abs(i["K"] / k0 - 1).max() > 0.02 or i["w"] != self.cfg["input"]["full_w"]:
                            warn = (f"  WARNING: this recording's camera matrix differs from the training one (fx {i['K'][0]:.1f} vs {k0[0]:.1f}, "
                                    f"{i['w']}x{i['h']}); load the calibration the model was trained with")
                self.set_status(f"opened.{warn}")
                self.show(self.idx)
            elif kind == "frame":
                self.cache[msg[1]] = msg[2]
                while len(self.cache) > CACHE_FRAMES:
                    self.cache.popitem(last=False)
                if msg[1] == self.idx:
                    self.refresh_frame()
            elif kind == "error":
                self.set_status(f"{'frame ' + str(msg[1]) + ': ' if msg[1] is not None else ''}{msg[2]}")

    # ---- main thread: display ----
    def show(self, idx: int):
        if not self.num_frames:
            return
        self.idx = int(np.clip(idx, 0, self.num_frames - 1))
        dpg.set_value("slider", self.idx)
        dpg.set_value("pos", f"frame {self.idx} / {self.num_frames - 1}   ({self.idx / self.fps:.2f} s)")
        if self.idx in self.cache:
            self.refresh_frame()
        else:
            self.request_frame(self.idx)

    def refresh_frame(self):
        """Redraw everything that depends on the current frame's data and the controls (not the camera)."""
        r = self.cache.get(self.idx)
        if r is None:
            return
        thr = dpg.get_value("thr")
        self.fish = decode(r["pred"], thr) if (r["pred"] is not None and dpg.get_value("show_pred")) else []
        dpg.set_value("tex_frame", to_texture(overlay_frame(r["rgb"], self.fish, r["K"], self.idx, PANEL_W, PANEL_H)))
        lines = [f"fish {i + 1}: fork {fork_length_mm(P) / 10:.1f} cm | path {path_length_mm(P) / 10:.1f} cm | "
                 f"score {s:.2f} | z {P[:, 2].mean() / 1000:.2f} m" for i, (P, s) in enumerate(self.fish)]
        if r["pred"] is None:
            lines = ["no weights loaded: showing the point cloud only"]
        elif not self.fish:
            lines = ["no fish above the threshold"]
        dpg.set_value("fish_txt", "\n".join(lines))
        dpg.set_value("timing", f"read + depth {r['t_read']:.2f} s | network {r['t_net'] * 1000:.0f} ms")
        key = (self.idx, dpg.get_value("stride"), dpg.get_value("zmax"))
        if key != self.cloud_key:
            self.cloud, self.cloud_key = build_points(r["rgb"], r["depth"], r["K"], key[1], float(key[2])), key
            if not self.cam_ready and len(self.cloud[0]):
                self.cam.reset(np.median(self.cloud[0], axis=0).astype(float))
                self.cam_ready = True
        self.dirty3d = True
        self.frames_drawn += 1

    def draw3d(self):
        img = render_scene(*self.cloud, self.cam, PANEL_W, PANEL_H, dpg.get_value("psize"), [P for P, _ in self.fish])
        dpg.set_value("tex_3d", to_texture(img))
        self.dirty3d = False

    def tick(self):
        self.poll()
        # 3D mouse interaction
        if not self.modal:
            pos = np.array(dpg.get_mouse_pos(local=False), float)
            down = [dpg.is_mouse_button_down(b) for b in (0, 1, 2)]
            if any(down):
                if self.drag is None and dpg.is_item_hovered("img3d"):
                    self.drag = [down.index(True), pos]
                elif self.drag is not None:
                    d = pos - self.drag[1]
                    (self.cam.rotate if self.drag[0] == 0 else self.cam.pan)(d[0], d[1])
                    self.drag[1] = pos
                    self.dirty3d = self.dirty3d or bool(d.any())
            else:
                self.drag = None
        if self.playing and self.idx in self.cache and self.idx < self.num_frames - 1:
            self.show(self.idx + int(dpg.get_value("step")))
        elif self.playing and self.idx >= self.num_frames - 1:
            self.playing = False
        if self.dirty3d:
            self.draw3d()

    # ---- callbacks ----
    def on_key(self, _s, key):
        if self.modal or not self.num_frames:
            return
        shift = dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)
        step = round(self.fps) if shift else int(dpg.get_value("step"))
        if key == dpg.mvKey_Left:
            self.show(self.idx - step)
        elif key == dpg.mvKey_Right:
            self.show(self.idx + step)
        elif key == dpg.mvKey_Spacebar:
            self.playing = not self.playing
        elif key == dpg.mvKey_R:
            self.reset_view()

    def on_wheel(self, _s, delta):
        if self.modal:
            return
        if dpg.is_item_hovered("img3d"):
            self.cam.zoom(delta)
            self.dirty3d = True
        elif self.num_frames:
            self.show(self.idx - int(delta) * int(dpg.get_value("step")))

    def reset_view(self):
        if len(self.cloud[0]):
            self.cam.reset(np.median(self.cloud[0], axis=0).astype(float))
            self.dirty3d = True

    def open_dialog(self, tag):
        self.modal = True
        dpg.show_item(tag)

    @staticmethod
    def chosen(app_data) -> Path:
        sel = app_data.get("selections") or {}
        return Path(next(iter(sel.values()))) if sel else Path(app_data["file_path_name"])

    def on_weights(self, _s, app_data):
        self.modal = False
        p = self.chosen(app_data)
        if p.is_file():
            self.load_weights(p)
        else:
            self.set_status(f"not a file: {p}")

    def on_svo(self, _s, app_data):
        self.modal = False
        p = self.chosen(app_data)
        if p.is_file():
            self.request_open(p)
        else:
            self.set_status(f"not a file: {p}")

    def on_calib(self, _s, app_data):
        self.modal = False
        p = self.chosen(app_data)
        if not p.is_file():
            self.set_status(f"not a calibration file: {p}")
            return
        self.user_calibration = p
        if self.svo is not None:
            self.request_open(self.svo)
        else:
            self.set_status(f"calibration set to {p.name}; it is used when a recording is opened")

    def on_cancel(self, *_):
        self.modal = False

    def toggle_play(self):
        self.playing = not self.playing

    def build(self):
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        weights_dir = OUTPUTS_DIR / "fishnet" if (OUTPUTS_DIR / "fishnet").is_dir() else OUTPUTS_DIR      # the notebooks write to other folders under outputs/ too
        with dpg.texture_registry():
            dpg.add_dynamic_texture(PANEL_W, PANEL_H, to_texture(np.full((PANEL_H, PANEL_W, 3), BG, np.uint8)), tag="tex_frame")
            dpg.add_dynamic_texture(PANEL_W, PANEL_H, to_texture(np.full((PANEL_H, PANEL_W, 3), BG, np.uint8)), tag="tex_3d")
        for tag, cb, start, exts in (
            ("dlg_weights", self.on_weights, weights_dir, (".pt", ".pth")),
            ("dlg_svo", self.on_svo, DATA_DIR, (".svo2", ".svo")),
            ("dlg_calib", self.on_calib, OUTPUTS_DIR / "calibration", (".yml", ".yaml")),
            ("dlg_cfg_load", self.on_load_config, CONFIG_DIR, (".json",)),
            ("dlg_cfg_save", self.on_save_config, CONFIG_DIR, (".json",)),
        ):
            with dpg.file_dialog(show=False, modal=True, tag=tag, width=720, height=460, callback=cb, cancel_callback=self.on_cancel,
                                 default_path=str(start if start.exists() else Path.home())):
                for e in exts:
                    dpg.add_file_extension(e, color=(0, 255, 0))
        with dpg.window(tag="main"):
            with dpg.group(horizontal=True):
                dpg.add_button(label="Load weights...", callback=lambda: self.open_dialog("dlg_weights"))
                dpg.add_button(label="Open SVO...", callback=lambda: self.open_dialog("dlg_svo"))
                dpg.add_button(label="Load calibration...", callback=lambda: self.open_dialog("dlg_calib"))
                dpg.add_spacer(width=30)
                dpg.add_button(label="Load config...", callback=lambda: self.open_dialog("dlg_cfg_load"))
                dpg.add_button(label="Save config...", callback=lambda: self.open_dialog("dlg_cfg_save"))
            dpg.add_text("weights: none loaded (point cloud only)", tag="weights_txt", color=(150, 200, 255))
            dpg.add_text("recording: none", tag="svo_txt", color=(150, 200, 255))
            dpg.add_text("", tag="status", color=(255, 220, 120), wrap=PANEL_W * 2)
            with dpg.group(horizontal=True):
                dpg.add_text("Frame with predicted skeletons (fork length in cm)", color=(150, 150, 150))
                dpg.add_spacer(width=PANEL_W - 400)
                dpg.add_text("Point cloud (drag: rotate, right-drag: pan, wheel: zoom, R: reset)", color=(150, 150, 150))
            with dpg.group(horizontal=True):
                dpg.add_image("tex_frame", width=PANEL_W, height=PANEL_H, tag="img_frame")
                dpg.add_image("tex_3d", width=PANEL_W, height=PANEL_H, tag="img3d")
            dpg.add_slider_int(tag="slider", width=PANEL_W * 2 + 8, enabled=False, clamped=True, format="",
                               callback=lambda _s, v: self.show(v))
            with dpg.group(horizontal=True):
                dpg.add_button(label="Play / pause (Space)", callback=self.toggle_play)
                dpg.add_combo((1, 2, 5, 10, 30, 100), default_value=1, width=70, label="step", tag="step")
                dpg.add_text("", tag="pos")
                dpg.add_text("", tag="timing", color=(150, 150, 150))
            with dpg.group(horizontal=True):
                dpg.add_checkbox(label="predictions", tag="show_pred", default_value=True, callback=lambda *_: self.refresh_frame())
                dpg.add_slider_float(label="threshold", tag="thr", default_value=0.3, min_value=0.05, max_value=0.95, width=160,
                                     callback=lambda *_: self.refresh_frame())
                dpg.add_slider_int(label="cloud: every n-th pixel", tag="stride", default_value=3, min_value=1, max_value=8, width=120,
                                   callback=lambda *_: self.refresh_frame())
                dpg.add_slider_int(label="point size", tag="psize", default_value=3, min_value=1, max_value=4, width=100,
                                   callback=lambda *_: setattr(self, "dirty3d", True))
                dpg.add_slider_int(label="farthest (mm)", tag="zmax", default_value=3000, min_value=500, max_value=10000, width=140,
                                   callback=lambda *_: self.refresh_frame())
            with dpg.group(horizontal=True):
                for i, (name, c) in enumerate(zip(KEYPOINTS, KP_RGB)):
                    dpg.add_text(f"* {name}", color=c, tag=f"kp{i}")
            dpg.add_text("", tag="fish_txt")
        with dpg.handler_registry():
            dpg.add_key_press_handler(callback=self.on_key)
            dpg.add_mouse_wheel_handler(callback=self.on_wheel)

    def close(self):
        self.stop = True
        self.wake.set()
        self.worker.join(timeout=10)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--weights", type=Path, help="checkpoint written by the notebook (or use the button)")
    p.add_argument("--svo", type=Path, help="recording to open (or use the button)")
    p.add_argument("--calibration", type=Path, help="OpenCV calibration YAML (default: the one the checkpoint was trained with, if it exists)")
    p.add_argument("--depth-mode", help="sl.DEPTH_MODE name (default: the checkpoint's, else NEURAL)")
    p.add_argument("--frame", type=int, help="frame to show first")
    p.add_argument("--config", type=Path, help="JSON setup written by 'Save config...'")
    p.add_argument("--screenshot", type=Path, help=argparse.SUPPRESS)    # test hook: save the window once a frame is shown, then exit
    a = p.parse_args()

    dpg.create_context()
    app = App(a.calibration, a.depth_mode)
    app.build()
    dpg.create_viewport(title="Fish skeleton viewer", width=PANEL_W * 2 + 40, height=PANEL_H + 330)
    dpg.setup_dearpygui()
    dpg.set_primary_window("main", True)
    dpg.show_viewport()
    d, base = {}, Path.cwd()
    if a.config:
        d, base = json.loads(a.config.read_text(encoding="utf8")), a.config.resolve().parent
    for key, val in (("weights", a.weights), ("svo", a.svo), ("calibration", a.calibration), ("depth_mode", a.depth_mode), ("frame", a.frame)):
        if val is not None:
            d[key] = str(val.resolve()) if isinstance(val, Path) else val
    if d:
        app.apply_config(d, Path.cwd() if not a.config else base)
    shot_at = None
    try:
        while dpg.is_dearpygui_running():
            app.tick()
            dpg.render_dearpygui_frame()
            if a.screenshot:
                if shot_at is None and app.frames_drawn and not app.dirty3d:
                    shot_at = dpg.get_frame_count() + 5
                elif shot_at is not None and dpg.get_frame_count() == shot_at:
                    dpg.output_frame_buffer(str(a.screenshot))
                elif shot_at is not None and dpg.get_frame_count() > shot_at + 10:
                    break
    finally:
        app.close()
        dpg.destroy_context()


if __name__ == "__main__":
    sys.exit(main())
