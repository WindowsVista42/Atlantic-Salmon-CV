"""Window to choose a recording and start the WebXR point cloud server (see atlantic_salmon_cv/xr_server.py).

Usage:
    uv run python scripts/xr_server_gui.py [recording.svo2] [--calibration file.yml | --factory] [--depth-mode NEURAL]

Pick the recording, calibration (an OpenCV YAML, or the factory one), depth mode, frame range and point filter, then press
Start. Open one of the listed URLs in a browser: on the Quest use the https://<this PC's address>:8443/ one (accept the
one-time certificate warning), on this PC http://localhost:8000/ works too. Every page shows a random frame of the
recording as a 1:1 scale point cloud on black and swaps it every few seconds.

Changing a setting while the server runs updates it: a new recording, calibration or depth mode reopens the SDK reader
(the pages show a "server: opening..." message meanwhile); the rest apply from the next frame a page requests.
The first NEURAL depth run on a machine optimises the model for the GPU and can take minutes.
Windows may ask to allow Python through the firewall the first time: allow it on private networks, or the Quest cannot connect.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import dearpygui.dearpygui as dpg

from atlantic_salmon_cv.paths import DATA_DIR, OUTPUTS_DIR, PRIMARY_CALIBRATION
from atlantic_salmon_cv.xr_server import Engine, Settings, XrServer

NEW_SESSION = "(new session)"
DEPTH_MODES = ["NEURAL", "NEURAL_LIGHT", "NEURAL_PLUS", "ULTRA", "QUALITY", "PERFORMANCE"]


class App:
    def __init__(self, svo: Path | None, calibration: Path | None, depth_mode: str):
        self.engine = Engine()
        self.server = XrServer(self.engine)
        self.svo = svo
        self.calibration = calibration
        self.depth_mode = depth_mode
        self._modal_open = False
        self._session_names: list[str] | None = None

    # ---- settings -> engine -------------------------------------------------------------------------------------------
    def settings(self) -> Settings:
        return Settings(svo=self.svo, calibration=self.calibration, depth_mode=dpg.get_value("depth_mode"),
                        frame_lo=dpg.get_value("lo"), frame_hi=dpg.get_value("hi"), stride=dpg.get_value("stride"),
                        min_mm=dpg.get_value("min_mm"), max_mm=dpg.get_value("max_mm"), interval_s=dpg.get_value("interval"),
                        skip_s=dpg.get_value("skip_s"), prefetch=dpg.get_value("prefetch"))

    def apply(self, *_) -> None:
        """Push the widgets' values to the engine (reopens the reader if the recording, calibration or depth mode changed)."""
        self.engine.configure(self.settings())
        dpg.set_value("svo_text", str(self.svo) if self.svo else "no recording chosen")
        dpg.set_value("calib_text", str(self.calibration) if self.calibration else "factory calibration")

    # ---- dialogs ------------------------------------------------------------------------------------------------------
    def _on_svo(self, _s, app_data) -> None:
        self._modal_open = False
        self.svo = Path(app_data["file_path_name"])
        self.apply()

    def _on_calib(self, _s, app_data) -> None:
        self._modal_open = False
        selections = app_data.get("selections") or {}
        path = Path(next(iter(selections.values()))) if selections else Path(app_data["file_path_name"])
        if not path.is_file():
            dpg.set_value("status", f"Not a calibration file: {path}. Pick a .yml file (select it, then OK).")
            return
        self.calibration = path
        self.apply()

    def _on_cancel(self, *_) -> None:
        self._modal_open = False

    def _use_primary(self) -> None:
        self.calibration = PRIMARY_CALIBRATION
        self.apply()

    def _use_factory(self) -> None:
        self.calibration = None
        self.apply()

    def _on_resume(self, _s, value) -> None:
        self.engine.resume_name = None if value == NEW_SESSION else value

    def _sync_sessions(self) -> None:
        names = self.engine.annotations.list_sessions()
        if names != self._session_names:
            self._session_names = names
            dpg.configure_item("resume", items=[NEW_SESSION] + names)
        want = self.engine.resume_name or NEW_SESSION                   # "start" consumes the choice
        if dpg.get_value("resume") != want:
            dpg.set_value("resume", want)

    # ---- start / stop -------------------------------------------------------------------------------------------------
    def start(self) -> None:
        self.engine.configure(self.settings())
        try:
            self.server.start(dpg.get_value("http_port"), dpg.get_value("https_port"))
        except OSError as e:
            dpg.set_value("status", f"Could not start: {e} (is the port in use? change it and try again)")
            return
        dpg.set_value("status", self.server.warning)
        self._sync_buttons()

    def stop(self) -> None:
        self.server.stop()
        dpg.set_value("status", "")
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        running = self.server.running
        dpg.configure_item("start_btn", enabled=not running)
        dpg.configure_item("stop_btn", enabled=running)
        dpg.configure_item("http_port", enabled=not running)
        dpg.configure_item("https_port", enabled=not running)

    def tick(self) -> None:
        e = self.engine
        dpg.set_value("urls", "\n".join(self.server.urls) if self.server.running else "server stopped")
        dpg.set_value("engine", f"engine: {e.state}: {e.message}")
        last = f"; last frame {e.last['idx']}: {e.last['points']:,} points, {e.last['bytes'] / 1024:.0f} KB, {e.last['secs']:.2f} s" if e.last else ""
        clients = e.clients()
        dpg.set_value("clients", f"frames served: {e.served}{last}\npages connected (last 30 s): {', '.join(clients) if clients else 'none'}")
        a = e.session_summary()
        dpg.set_value("annotation", f"session {a['name']}: {len(a['labeled'])} frames labeled, "
                                    f"{sum(n for _, n in a['labeled'])} fish\n{a['path']}" if a["active"] else "no annotation session open")
        dpg.configure_item("interval", enabled=not a["active"])          # frames only swap by themselves while viewing
        self._sync_sessions()

    def close(self) -> None:
        self.server.stop()

    # ---- UI -----------------------------------------------------------------------------------------------------------
    def build(self) -> None:
        with dpg.file_dialog(show=False, modal=True, tag="svo_dialog", width=700, height=450,
                             default_path=str(DATA_DIR if DATA_DIR.exists() else Path.home()),
                             callback=self._on_svo, cancel_callback=self._on_cancel):
            dpg.add_file_extension(".svo2", color=(0, 255, 0))
            dpg.add_file_extension(".svo", color=(0, 255, 0))
        calib_dir = OUTPUTS_DIR / "calibration"
        with dpg.file_dialog(show=False, modal=True, tag="calib_dialog", width=700, height=450,
                             default_path=str(calib_dir if calib_dir.exists() else OUTPUTS_DIR),
                             callback=self._on_calib, cancel_callback=self._on_cancel):
            dpg.add_file_extension(".yml", color=(0, 255, 0))
            dpg.add_file_extension(".yaml", color=(0, 255, 0))
        with dpg.window(tag="main"):
            with dpg.group(horizontal=True):
                dpg.add_button(label="Open SVO...", callback=lambda: dpg.show_item("svo_dialog"))
                dpg.add_text("", tag="svo_text")
            with dpg.group(horizontal=True):
                dpg.add_button(label="Load calibration...", callback=lambda: dpg.show_item("calib_dialog"))
                dpg.add_button(label="Use primary", callback=self._use_primary)
                dpg.add_button(label="Use factory", callback=self._use_factory)
                dpg.add_text("", tag="calib_text", color=(255, 220, 120))
            dpg.add_combo(DEPTH_MODES, label="depth mode", tag="depth_mode", default_value=self.depth_mode, width=160, callback=self.apply)
            dpg.add_separator()
            dpg.add_text("Which frames pages pick from, and what the cloud contains:", color=(150, 150, 150))
            with dpg.group(horizontal=True):
                dpg.add_input_int(label="first frame", tag="lo", default_value=0, min_value=0, min_clamped=True, width=110,
                                  step=100, callback=self.apply)
                dpg.add_input_int(label="last frame (-1 = end)", tag="hi", default_value=-1, min_value=-1, min_clamped=True,
                                  width=110, step=100, callback=self.apply)
            dpg.add_slider_int(label="keep every n-th pixel", tag="stride", default_value=2, min_value=1, max_value=8, width=200, callback=self.apply)
            dpg.add_slider_float(label="nearest (mm)", tag="min_mm", default_value=200.0, min_value=0.0, max_value=3000.0, width=200, callback=self.apply)
            dpg.add_slider_float(label="farthest (mm)", tag="max_mm", default_value=3000.0, min_value=300.0, max_value=10000.0, width=200, callback=self.apply)
            dpg.add_slider_float(label="seconds per frame", tag="interval", default_value=7.0, min_value=2.0, max_value=60.0, width=200, callback=self.apply)
            dpg.add_separator()
            dpg.add_text("Annotation (the session is started and ended from the headset, with the left grip):", color=(150, 150, 150))
            dpg.add_slider_float(label="up/down jump (seconds)", tag="skip_s", default_value=1.0, min_value=0.5, max_value=20.0, format="%.1f", width=200, callback=self.apply)
            dpg.add_slider_int(label="prefetch +-k frames", tag="prefetch", default_value=2, min_value=0, max_value=8, width=200, callback=self.apply)
            dpg.add_combo([NEW_SESSION], label="next session", tag="resume", default_value=NEW_SESSION, width=260, callback=self._on_resume)
            dpg.add_text("", tag="annotation", color=(255, 220, 120), wrap=700)
            dpg.add_separator()
            with dpg.group(horizontal=True):
                dpg.add_button(label="Start server", tag="start_btn", callback=self.start)
                dpg.add_button(label="Stop server", tag="stop_btn", callback=self.stop, enabled=False)
                dpg.add_input_int(label="http port", tag="http_port", default_value=8000, width=90, step=0)
                dpg.add_input_int(label="https port", tag="https_port", default_value=8443, width=90, step=0)
            dpg.add_text("", tag="urls", color=(120, 255, 160))
            dpg.add_text("", tag="engine", color=(150, 200, 255), wrap=700)
            dpg.add_text("", tag="clients")
            dpg.add_text("", tag="status", color=(255, 160, 120), wrap=700)
        self.apply()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("svo", type=Path, nargs="?", help="recording to serve (or use the Open button)")
    p.add_argument("--calibration", type=Path, default=None, help="OpenCV calibration YAML (default: the primary underwater one in configs/)")
    p.add_argument("--factory", action="store_true", help="use the factory calibration instead")
    p.add_argument("--depth-mode", default="NEURAL", choices=DEPTH_MODES)
    args = p.parse_args()

    handler = logging.StreamHandler(sys.stdout)       # flushes every record, so lines appear as they happen
    handler.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(message)s", "%H:%M:%S"))
    logging.getLogger("xr").addHandler(handler)
    logging.getLogger("xr").setLevel(logging.INFO)

    dpg.create_context()
    calibration = None if args.factory else args.calibration or PRIMARY_CALIBRATION
    app = App(args.svo, calibration, args.depth_mode)
    app.build()
    dpg.create_viewport(title="WebXR point cloud server", width=760, height=760)
    dpg.setup_dearpygui()
    dpg.set_primary_window("main", True)
    dpg.show_viewport()
    last = 0.0
    try:
        while dpg.is_dearpygui_running():
            if time.perf_counter() - last > 0.25:
                app.tick()
                last = time.perf_counter()
            dpg.render_dearpygui_frame()
    finally:
        app.close()
        dpg.destroy_context()


if __name__ == "__main__":
    main()
