"""Scrub a ZED recording and look at its depth as a colour point cloud, in a 3D window that can follow the scrub.

Usage:
    uv run python scripts/pointcloud_viewer.py [path/to/recording.svo2] [--depth-mode NEURAL] [--calibration file.yml]

Scrub with the slider / keys exactly like the frame picker. Depth is computed by the SDK in a background thread, so
scrubbing and playback stay smooth:
    Live 3D (checkbox / L)   opens a 3D window (scripts/view_pointcloud.py --live, a separate process) and keeps it
                             updated: every frame you land on is sent for depth, and the newest request wins, so if you
                             move faster than depth can run it skips ahead. The 3D window keeps the view you rotated to.
    D                        compute depth for the current frame once, write outputs/pointclouds/<recording>_<frame>.ply
                             and open it in its own 3D window (stays open; open as many as you like).
The cloud is the SDK's XYZ for the rectified left image, coloured from that image. The depth colour map of the
latest result is shown next to the image.

Controls (scrub window):
    Slider              scrub
    Left / Right        step 1 frame (hold Shift: ~1 s)
    Mouse wheel         step 5 frames
    Space               play / pause (with Live 3D on, the 3D view follows as fast as depth can run)
    L                   Live 3D on/off        D   one-off cloud for this frame
Calibration: the window starts on the factory calibration. "Load calibration..." opens an OpenCV calibration YAML
(the format scripts/atlantic_salmon_cv/calibration.py `write_opencv_yaml` writes; see docs/zed-calibration-notes.md,
Stage 4a), "Use factory" goes back. Switching reopens the readers (about a second) and keeps your frame; if the SDK
refuses a file it says so and keeps the previous calibration. The line under the buttons shows what the SDK reports.
--calibration loads a file at start-up instead. Note: depth, the point cloud and the preview all use the active
calibration, because the SDK rectifies with it.
The first depth computation opens the depth engine; with NEURAL the first ever run optimises the model for the GPU
(minutes), later opens are faster.
"""

import argparse
import queue
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import dearpygui.dearpygui as dpg
import numpy as np

from atlantic_salmon_cv.paths import DATA_DIR, OUTPUTS_DIR
from atlantic_salmon_cv.pointcloud import build_cloud, save_live, save_ply
from atlantic_salmon_cv.zed_io import CorruptedFrame, SvoReader

EYE_W, EYE_H = 800, 450
CACHE_SIZE = 32
WHEEL_STEP = 5
LIVE_FILE = OUTPUTS_DIR / "pointclouds" / "_live.npz"
VIEW_SCRIPT = Path(__file__).with_name("view_pointcloud.py")


class Viewer:
    def __init__(self, depth_mode: str, calibration: Path | None):
        self.depth_mode = depth_mode
        self.calibration = calibration
        self.scrub: SvoReader | None = None      # images only (fast), used by the window thread
        self.path: Path | None = None
        self.idx = 0
        self.playing = False
        self._last_tick = 0.0
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._depth_vis: dict[int, np.ndarray] = {}      # frame -> depth colour map (EYE_H x EYE_W x 3, RGB)
        self._modal_open = False
        self.live_on = False
        self.live_proc: subprocess.Popen | None = None
        self.live_ready = False                   # window is showing: a redraw is safe
        # depth worker (owns the depth SvoReader; the window thread never touches it)
        self._req_lock = threading.Lock()
        self._req: tuple | None = None
        self._wake = threading.Event()
        self._results: queue.Queue = queue.Queue()
        self._stop = False
        self._engine = "not opened yet"
        self._worker: threading.Thread | None = None
        self._busy = False
        self._live_times: list[float] = []

    # ---- loading / display ------------------------------------------------------------------------------------
    def open(self, path: Path) -> None:
        self.path = path
        self._start(0)

    def _start(self, idx: int) -> None:
        """(Re)open the preview reader and restart the depth worker with the current calibration. May raise if the
        SDK refuses the calibration file."""
        self.shutdown_worker()
        if self.scrub:
            self.scrub.close()
            self.scrub = None
        self.scrub = SvoReader(self.path, calibration_file=self.calibration)
        self._cache.clear()
        self._depth_vis.clear()
        self.playing = False
        self._stop = False
        self._engine = "not opened yet"
        self._worker = threading.Thread(target=self._worker_loop, args=(self.path,), daemon=True)
        self._worker.start()
        dpg.configure_item("slider", max_value=max(0, self.scrub.num_frames - 1), enabled=True)
        dpg.set_value("title", f"{self.path.name}  ({self.scrub.width}x{self.scrub.height}, {self.scrub.fps:g} fps, "
                               f"{self.scrub.num_frames} frames)   depth: {self.depth_mode}")
        raw = self.scrub.calibration()["raw"]
        dpg.set_value("calib", f"calibration: {self.calibration.name if self.calibration else 'factory'}   |   SDK reports: "
                               f"raw fx {raw['left']['fx']:.1f} px, baseline {raw['baseline_mm']:.2f} mm, "
                               f"lens model {raw['left']['distortion_model']}")
        self.show(idx)

    @staticmethod
    def check_calibration_file(path: Path) -> str:
        """What looks wrong with a calibration YAML ('' if nothing does). The SDK itself only says 'INVALID CALIBRATION
        FILE', and says the same for a folder or a path that does not exist."""
        if path.is_dir():
            return "this is a folder, not a file"
        if not path.exists():
            return "the file does not exist"
        fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        if not fs.isOpened():
            return "OpenCV cannot read it as YAML"
        problems = [k for k in ("Size", "K_LEFT", "K_RIGHT", "R", "T") if fs.getNode(k).empty()]
        if fs.getNode("D_LEFT_FE").empty() and fs.getNode("D_LEFT").empty():
            problems.append("D_LEFT_FE (or D_LEFT)")
        if fs.getNode("D_RIGHT_FE").empty() and fs.getNode("D_RIGHT").empty():
            problems.append("D_RIGHT_FE (or D_RIGHT)")
        out = f"missing keys: {', '.join(problems)}" if problems else ""
        T = fs.getNode("T").mat()
        if T is not None and T.size == 3 and T.ravel()[0] >= 0:
            out += ("; " if out else "") + "T[0] is not negative (the SDK needs the OpenCV convention, T[0] about -baseline)"
        return out

    def set_calibration(self, file: Path | None) -> None:
        """Switch to an OpenCV calibration YAML (or back to factory with None); keeps the current frame. If the SDK
        refuses the file the previous calibration is restored. A refusal of a file that looks fine is retried once."""
        old = self.calibration
        name = file.name if file else "factory"
        if file is not None:
            print(f"[calibration] loading {file}", flush=True)
        self.calibration = file
        if self.path is None:
            dpg.set_value("calib", f"calibration: {name} (applied when a recording is opened)")
            return
        idx = self.idx
        note = ""
        for attempt in (1, 2):
            try:
                self._start(idx)
                dpg.set_value("status", f"Calibration switched to {name}{note}; depth and the live 3D view use it from the next frame on.")
                if self.live_on:
                    self._request(self.idx, static=False)
                return
            except Exception as e:
                problem = self.check_calibration_file(file) if file is not None else ""
                print(f"[calibration] attempt {attempt} failed for {file}: {e}", flush=True)
                if attempt == 1 and file is not None and not problem:
                    time.sleep(1.0)          # file looks fine: maybe a transient refusal, try once more
                    note = " (the SDK refused it on the first try and accepted it on the second)"
                    continue
                self.calibration = old
                self._start(idx)
                dpg.set_value("status", f"Could not use {file}: {e}"
                                        + (f"  File check: {problem}." if problem else "  The file looks fine to us, so this may be the SDK.")
                                        + f" Kept the previous calibration ({old.name if old else 'factory'}).")
                return

    @staticmethod
    def _fit(img_bgr: np.ndarray) -> np.ndarray:
        scale = min(EYE_W / img_bgr.shape[1], EYE_H / img_bgr.shape[0])
        small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        out = np.zeros((EYE_H, EYE_W, 3), np.uint8)
        h, w = small.shape[:2]
        out[(EYE_H - h) // 2:(EYE_H - h) // 2 + h, (EYE_W - w) // 2:(EYE_W - w) // 2 + w] = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        return out

    def _left_preview(self, i: int) -> np.ndarray:
        if i not in self._cache:
            left, _ = self.scrub.read(i)
            self._cache[i] = self._fit(left)
            if len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(i)
        return self._cache[i]

    def show(self, i: int, request: bool = True) -> None:
        if not self.scrub:
            return
        self.idx = max(0, min(self.scrub.num_frames - 1, i))
        canvas = np.zeros((EYE_H, EYE_W * 2, 4), np.uint8)
        canvas[..., 3] = 255
        try:
            canvas[:, :EYE_W, :3] = self._left_preview(self.idx)
            if self.idx in self._depth_vis:
                canvas[:, EYE_W:, :3] = self._depth_vis[self.idx]
        except CorruptedFrame:
            dpg.set_value("status", f"Frame {self.idx} is corrupted in the recording")
        dpg.set_value("tex", (canvas.astype(np.float32) / 255.0).ravel())
        dpg.set_value("slider", self.idx)
        dpg.set_value("pos", f"frame {self.idx} / {self.scrub.num_frames - 1}   t = {self.idx / self.scrub.fps:.2f} s"
                             + ("" if self.idx in self._depth_vis else "     (no depth for this frame yet)"))
        if request and self.live_on:
            self._request(self.idx, static=False)

    # ---- depth worker ---------------------------------------------------------------------------------------------
    def _request(self, idx: int, static: bool) -> None:
        """Ask the worker for depth at idx. Latest request wins; a pending one-off ('static') request is kept."""
        lo, hi, stride = dpg.get_value("min_mm"), dpg.get_value("max_mm"), dpg.get_value("stride")
        with self._req_lock:
            keep = self._req is not None and self._req[4]
            self._req = (idx, lo, hi, stride, static or keep, self.live_on)
        self._wake.set()

    def _worker_loop(self, path: Path) -> None:
        depth: SvoReader | None = None
        try:
            while True:
                self._wake.wait()
                self._wake.clear()
                if self._stop:
                    break
                with self._req_lock:
                    req, self._req = self._req, None
                if req is None:
                    continue
                idx, lo, hi, stride, static, live = req
                self._busy = True
                try:
                    if depth is None:
                        self._engine = f"opening the {self.depth_mode} depth engine (first time can take minutes)..."
                        t0 = time.time()
                        depth = SvoReader(path, depth_mode=self.depth_mode, calibration_file=self.calibration)
                        self._engine = f"{self.depth_mode} engine open (took {time.time() - t0:.0f} s)"
                    t0 = time.time()
                    rect, _ = depth.read(idx)
                    xyz = depth.read_xyz(idx)
                    pts, rgb = build_cloud(xyz, rect, min_mm=lo, max_mm=hi, stride=stride)
                    z = xyz[..., 2]
                    vis = cv2.applyColorMap((np.clip(np.nan_to_num((z - lo) / max(hi - lo, 1.0), nan=0.0, posinf=1.0, neginf=0.0), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                    vis[~np.isfinite(z) | (z < lo) | (z > hi)] = 0
                    res = {"idx": idx, "vis": vis, "n": len(pts), "static": static, "ply": None}
                    if len(pts):
                        res["z_pct"] = tuple(float(np.percentile(pts[:, 2], q)) * 1000 for q in (5, 50, 95))
                        if live:
                            save_live(LIVE_FILE, pts, rgb)
                        if static:
                            res["ply"] = OUTPUTS_DIR / "pointclouds" / f"{path.stem}_{idx:06d}.ply"
                            save_ply(res["ply"], pts, rgb)
                    res["secs"] = time.time() - t0
                    self._results.put(res)
                except CorruptedFrame:
                    self._results.put({"idx": idx, "error": f"frame {idx} is corrupted in the recording"})
                except Exception as e:      # keep the worker alive; show the problem in the window
                    self._results.put({"idx": idx, "error": f"depth failed at frame {idx}: {type(e).__name__}: {e}"})
                finally:
                    self._busy = False
        finally:
            if depth is not None:
                depth.close()

    def shutdown_worker(self) -> None:
        if self._worker is not None:
            self._stop = True
            self._wake.set()
            self._worker.join(timeout=30)
            self._worker = None

    # ---- per-frame update (window thread) -----------------------------------------------------------------------------
    def _launch(self, cmd: list[str]) -> subprocess.Popen:
        return subprocess.Popen(cmd)

    def tick(self) -> None:
        """Advance playback, then apply finished depth results. Called once per rendered frame."""
        if self.playing and self.scrub:
            now = time.perf_counter()
            n = int((now - self._last_tick) * self.scrub.fps)
            if n >= 1:
                self._last_tick += n / self.scrub.fps
                if self.idx + n >= self.scrub.num_frames - 1:
                    self.playing = False
                self.show(self.idx + n)
        redraw = False
        while True:
            try:
                res = self._results.get_nowait()
            except queue.Empty:
                break
            if "error" in res:
                dpg.set_value("status", res["error"])
                continue
            self._depth_vis[res["idx"]] = self._fit(res["vis"])
            if res["n"] == 0:
                dpg.set_value("status", f"Frame {res['idx']}: no points with depth in the chosen range")
            else:
                lo5, med, hi95 = res["z_pct"]
                if res["ply"] is not None:
                    self._launch([sys.executable, str(VIEW_SCRIPT), str(res["ply"])])
                dpg.set_value("status", f"Frame {res['idx']}: {res['n']:,} points, depth {lo5:.0f}-{hi95:.0f} mm "
                                        f"(5th-95th pct), median {med:.0f} mm; {res['secs']:.2f} s"
                              + (f"; saved {res['ply'].name} and opened it" if res["ply"] else ""))
            if res["idx"] == self.idx:
                redraw = True
        if redraw:
            self.show(self.idx, request=False)
        dpg.set_value("engine", f"depth engine: {self._engine}" + ("  [working...]" if self._busy else ""))

    # ---- input ----------------------------------------------------------------------------------------------------------
    def compute(self) -> None:
        if self.scrub and not self._modal_open:
            self._request(self.idx, static=True)
            dpg.set_value("status", f"Computing depth for frame {self.idx}...")

    def set_live(self, on: bool) -> None:
        self.live_on = on
        dpg.set_value("live", on)
        if on:
            if self.live_proc is None or self.live_proc.poll() is not None:
                if LIVE_FILE.exists():
                    LIVE_FILE.unlink()          # do not show a stale cloud from an earlier session
                self.live_proc = self._launch([sys.executable, str(VIEW_SCRIPT), "--live", str(LIVE_FILE)])
            self._request(self.idx, static=False)
            dpg.set_value("status", "Live 3D on: the 3D window opens when the first depth result is ready.")
        else:
            dpg.set_value("status", "Live 3D off (the 3D window stays open; close it when done).")

    def _on_key(self, _sender, key) -> None:
        if self._modal_open or not self.scrub:
            return
        shift = dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)
        step = round(self.scrub.fps) if shift else 1
        if key == dpg.mvKey_Left:
            self.show(self.idx - step)
        elif key == dpg.mvKey_Right:
            self.show(self.idx + step)
        elif key == dpg.mvKey_Spacebar:
            self.playing = not self.playing
            self._last_tick = time.perf_counter()
        elif key == dpg.mvKey_D:
            self.compute()
        elif key == dpg.mvKey_L:
            self.set_live(not self.live_on)

    def _on_wheel(self, _sender, delta) -> None:
        if not self._modal_open and self.scrub:
            self.show(self.idx - int(delta) * WHEEL_STEP)

    def _on_svo_chosen(self, _sender, app_data) -> None:
        self._modal_open = False
        self.open(Path(app_data["file_path_name"]))

    def _on_calib_chosen(self, _sender, app_data) -> None:
        self._modal_open = False
        selections = app_data.get("selections") or {}
        print(f"[calibration] dialog returned file_path_name={app_data.get('file_path_name')!r} selections={selections}", flush=True)
        path = Path(next(iter(selections.values()))) if selections else Path(app_data["file_path_name"])
        if not path.is_file():
            dpg.set_value("status", f"Not a calibration file: {path} ({self.check_calibration_file(path)}). "
                                    "Pick a .yml file (double-clicking a folder opens it; select the file, then OK).")
            return
        self.set_calibration(path)

    def _on_cancel(self, *_) -> None:
        self._modal_open = False

    def _open_dialog(self) -> None:
        self._modal_open = True
        dpg.show_item("svo_dialog")

    def _open_calib_dialog(self) -> None:
        self._modal_open = True
        dpg.show_item("calib_dialog")

    def close(self) -> None:
        self.shutdown_worker()
        if self.scrub:
            self.scrub.close()
        if self.live_proc is not None and self.live_proc.poll() is None:
            self.live_proc.terminate()

    # ---- UI ------------------------------------------------------------------------------------------------------------
    def build(self) -> None:
        start = str(DATA_DIR if DATA_DIR.exists() else Path.home())
        with dpg.texture_registry():
            dpg.add_dynamic_texture(EYE_W * 2, EYE_H, np.zeros(EYE_W * 2 * EYE_H * 4, np.float32), tag="tex")
        with dpg.file_dialog(show=False, modal=True, tag="svo_dialog", width=700, height=450, default_path=start,
                             callback=self._on_svo_chosen, cancel_callback=self._on_cancel):
            dpg.add_file_extension(".svo2", color=(0, 255, 0))
            dpg.add_file_extension(".svo", color=(0, 255, 0))
        calib_start = OUTPUTS_DIR / "calibration"
        with dpg.file_dialog(show=False, modal=True, tag="calib_dialog", width=700, height=450,
                             default_path=str(calib_start if calib_start.exists() else OUTPUTS_DIR),
                             callback=self._on_calib_chosen, cancel_callback=self._on_cancel):
            dpg.add_file_extension(".yml", color=(0, 255, 0))
            dpg.add_file_extension(".yaml", color=(0, 255, 0))
        with dpg.window(tag="main"):
            with dpg.group(horizontal=True):
                dpg.add_button(label="Open SVO...", callback=self._open_dialog)
                dpg.add_button(label="Load calibration...", callback=self._open_calib_dialog)
                dpg.add_button(label="Use factory", callback=lambda: self.set_calibration(None))
                dpg.add_checkbox(label="Live 3D (L)", tag="live", callback=lambda _s, v: self.set_live(v))
                dpg.add_button(label="One-off cloud for this frame (D)", callback=lambda: self.compute())
                dpg.add_text("No recording loaded", tag="title")
            dpg.add_text("", tag="calib", color=(255, 220, 120))
            dpg.add_text("left: rectified left image (with the active calibration)     right: depth colour map (latest result for the frame)", color=(150, 150, 150))
            dpg.add_image("tex", width=EYE_W * 2, height=EYE_H)
            dpg.add_slider_int(tag="slider", width=EYE_W * 2, enabled=False, clamped=True,
                               callback=lambda _s, v: self.show(v), format="")
            dpg.add_text("", tag="pos")
            with dpg.group(horizontal=True):
                dpg.add_slider_float(label="nearest (mm)", tag="min_mm", default_value=200.0, min_value=0.0, max_value=3000.0, width=200)
                dpg.add_slider_float(label="farthest (mm)", tag="max_mm", default_value=3000.0, min_value=300.0, max_value=10000.0, width=200)
                dpg.add_slider_int(label="keep every n-th pixel", tag="stride", default_value=2, min_value=1, max_value=8, width=150)
            dpg.add_text("Left/Right: step | Shift: 1 s | Wheel: 5 frames | Space: play | L: live 3D | D: one-off cloud", color=(150, 150, 150))
            dpg.add_text("", tag="engine", color=(150, 200, 255))
            dpg.add_text("", tag="status", wrap=EYE_W * 2)
        with dpg.handler_registry():
            dpg.add_key_press_handler(callback=self._on_key)
            dpg.add_mouse_wheel_handler(callback=self._on_wheel)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("svo", type=Path, nargs="?", help="recording to load (or use the Open button)")
    p.add_argument("--depth-mode", default="NEURAL", help="an sl.DEPTH_MODE name (default NEURAL)")
    p.add_argument("--calibration", type=Path, default=None, help="OpenCV calibration YAML to use instead of the factory one")
    args = p.parse_args()

    dpg.create_context()
    v = Viewer(args.depth_mode, args.calibration)
    v.build()
    dpg.create_viewport(title="ZED depth point cloud viewer", width=EYE_W * 2 + 40, height=EYE_H + 290)
    dpg.setup_dearpygui()
    dpg.set_primary_window("main", True)
    dpg.show_viewport()
    if args.svo:
        v.open(args.svo)
    try:
        while dpg.is_dearpygui_running():
            v.tick()
            dpg.render_dearpygui_frame()
    finally:
        v.close()
        dpg.destroy_context()


if __name__ == "__main__":
    main()
