"""Minimal ZED recording player for picking frames to save (left + right, full resolution).

Each save writes rectified and unrectified (`_unrect`) pairs. The preview shows the rectified views.

Usage:
    uv run python scripts/frame_picker.py [path/to/recording.svo2]

Controls:
    Slider            scrub
    Left / Right      step 1 frame (hold Shift: ~1 second)
    Mouse wheel       step 5 frames
    Space             play / pause
    S or Save button  save current frame (first save asks for the output folder)
"""

import argparse
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import dearpygui.dearpygui as dpg
import numpy as np

from atlantic_salmon_cv.paths import DATA_DIR
from atlantic_salmon_cv.zed_io import CorruptedFrame, SvoReader

EYE_W, EYE_H = 800, 450  # preview size per eye (letterboxed); saved files stay full resolution
CACHE_SIZE = 32  # recent preview frames kept so stepping back and forth is instant
WHEEL_STEP = 5


class FramePicker:
    def __init__(self):
        self.reader: SvoReader | None = None
        self.idx = 0
        self.playing = False
        self._last_tick = 0.0
        self.save_dir: Path | None = None
        self.saved = 0
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._modal_open = False
        self._showing_corrupt = False

    # ---- loading / display -------------------------------------------------------------
    def open(self, path: Path) -> None:
        if self.reader:
            self.reader.close()
        self.reader = SvoReader(path)
        self._cache.clear()
        self.playing = False
        self.saved = 0
        dpg.configure_item("slider", max_value=max(0, self.reader.num_frames - 1), enabled=True)
        dpg.set_value("title", f"{path.name}  ({self.reader.width}x{self.reader.height} per eye, "
                               f"{self.reader.fps:g} fps, {self.reader.num_frames} frames)")
        self.show(0)

    def _preview(self, i: int) -> np.ndarray:
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        canvas = np.zeros((EYE_H, EYE_W * 2, 4), np.uint8)
        for n, eye in enumerate(self.reader.read(i)):
            scale = min(EYE_W / eye.shape[1], EYE_H / eye.shape[0])
            small = cv2.resize(eye, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            h, w = small.shape[:2]
            x0, y0 = n * EYE_W + (EYE_W - w) // 2, (EYE_H - h) // 2
            canvas[y0:y0 + h, x0:x0 + w] = cv2.cvtColor(small, cv2.COLOR_BGR2RGBA)
        canvas[..., 3] = 255
        self._cache[i] = canvas
        if len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return canvas

    def show(self, i: int) -> None:
        if not self.reader:
            return
        self.idx = max(0, min(self.reader.num_frames - 1, i))
        try:
            img = self._preview(self.idx)
            if self._showing_corrupt:  # clear only our own message, keep "Saved ..." etc.
                dpg.set_value("status", "")
            self._showing_corrupt = False
        except CorruptedFrame:
            self._showing_corrupt = True
            dpg.set_value("status", f"Frame {self.idx} is corrupted in the recording (not shown, can't be saved)")
            img = np.zeros((EYE_H, EYE_W * 2, 4), np.uint8)
            img[..., 3] = 255
        dpg.set_value("tex", (img.astype(np.float32) / 255.0).ravel())
        dpg.set_value("slider", self.idx)
        dpg.set_value("pos", f"frame {self.idx} / {self.reader.num_frames - 1}   "
                             f"t = {self.idx / self.reader.fps:.2f} s")

    # ---- saving ------------------------------------------------------------------------
    def request_save(self) -> None:
        if not self.reader:
            return
        if self.save_dir is None:
            self._modal_open = True
            dpg.show_item("dir_dialog")
        else:
            self._save()

    def _save(self) -> None:
        stem = f"{self.reader.path.stem}_{self.idx:06d}"
        # rectified (what the SDK uses for depth) and raw (what calibration needs)
        images = {}
        try:
            for suffix, (left, right) in (("", self.reader.read(self.idx)),
                                          ("_unrect", self.reader.read_unrectified(self.idx))):
                images[self.save_dir / f"{stem}{suffix}_left.png"] = left
                images[self.save_dir / f"{stem}{suffix}_right.png"] = right
        except CorruptedFrame:
            dpg.set_value("status", f"Frame {self.idx} is corrupted in the recording; not saved")
            return
        if any(p.exists() for p in images):
            dpg.set_value("status", f"Already saved: {stem}")
            return
        for p, img in images.items():
            cv2.imwrite(str(p), img)
        self.saved += 1
        dpg.set_value("status", f"Saved {stem} -> {self.save_dir}  ({self.saved} this session)")

    def _on_dir_chosen(self, _sender, app_data) -> None:
        self._modal_open = False
        self.save_dir = Path(app_data["file_path_name"])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self._save()

    def _on_svo_chosen(self, _sender, app_data) -> None:
        self._modal_open = False
        self.open(Path(app_data["file_path_name"]))

    def _on_cancel(self, *_) -> None:
        self._modal_open = False

    # ---- input -------------------------------------------------------------------------
    def _on_key(self, _sender, key) -> None:
        if self._modal_open or not self.reader:
            return
        shift = dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)
        step = round(self.reader.fps) if shift else 1
        if key == dpg.mvKey_Left:
            self.show(self.idx - step)
        elif key == dpg.mvKey_Right:
            self.show(self.idx + step)
        elif key == dpg.mvKey_Spacebar:
            self.playing = not self.playing
            self._last_tick = time.perf_counter()
        elif key == dpg.mvKey_S:
            self.request_save()

    def _on_wheel(self, _sender, delta) -> None:
        if not self._modal_open and self.reader:
            self.show(self.idx - int(delta) * WHEEL_STEP)  # wheel up = backwards, like a timeline

    def tick(self) -> None:
        """Advance playback in real time (called once per rendered frame)."""
        if not (self.playing and self.reader):
            return
        now = time.perf_counter()
        n = int((now - self._last_tick) * self.reader.fps)
        if n >= 1:
            self._last_tick += n / self.reader.fps
            if self.idx + n >= self.reader.num_frames - 1:
                self.playing = False
            self.show(self.idx + n)

    # ---- UI ----------------------------------------------------------------------------
    def build(self) -> None:
        start = str(DATA_DIR if DATA_DIR.exists() else Path.home())
        with dpg.texture_registry():
            dpg.add_dynamic_texture(EYE_W * 2, EYE_H, np.zeros(EYE_W * 2 * EYE_H * 4, np.float32),
                                    tag="tex")
        with dpg.file_dialog(show=False, modal=True, tag="svo_dialog", width=700, height=450,
                             default_path=start, callback=self._on_svo_chosen,
                             cancel_callback=self._on_cancel):
            dpg.add_file_extension(".svo2", color=(0, 255, 0))
            dpg.add_file_extension(".svo", color=(0, 255, 0))
        dpg.add_file_dialog(show=False, modal=True, tag="dir_dialog", width=700, height=450,
                            directory_selector=True, default_path=start,
                            callback=self._on_dir_chosen, cancel_callback=self._on_cancel)
        with dpg.window(tag="main"):
            with dpg.group(horizontal=True):
                dpg.add_button(label="Open SVO...", callback=self._open_dialog)
                dpg.add_button(label="Save frame (S)", callback=lambda: self.request_save())
                dpg.add_text("No recording loaded", tag="title")
            dpg.add_image("tex", width=EYE_W * 2, height=EYE_H)
            dpg.add_slider_int(tag="slider", width=EYE_W * 2, enabled=False, clamped=True,
                               callback=lambda _s, v: self.show(v), format="")
            dpg.add_text("", tag="pos")
            dpg.add_text("Left/Right: step  |  Shift: 1 s  |  Wheel: 5 frames  |  Space: play/pause",
                         color=(150, 150, 150))
            dpg.add_text("", tag="status")
        with dpg.handler_registry():
            dpg.add_key_press_handler(callback=self._on_key)
            dpg.add_mouse_wheel_handler(callback=self._on_wheel)

    def _open_dialog(self) -> None:
        self._modal_open = True
        dpg.show_item("svo_dialog")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("svo", type=Path, nargs="?", help="Recording to load (or use the Open button)")
    args = p.parse_args()

    dpg.create_context()
    picker = FramePicker()
    picker.build()
    dpg.create_viewport(title="Atlantic Salmon Computer Vision - Frame Picker",
                        width=EYE_W * 2 + 40, height=EYE_H + 170)
    dpg.setup_dearpygui()
    dpg.set_primary_window("main", True)
    dpg.show_viewport()
    if args.svo:
        picker.open(args.svo)
    try:
        while dpg.is_dearpygui_running():
            picker.tick()
            dpg.render_dearpygui_frame()
    finally:
        if picker.reader:
            picker.reader.close()
        dpg.destroy_context()


if __name__ == "__main__":
    main()
