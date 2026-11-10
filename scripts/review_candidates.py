"""Review calibration-board candidates from a scan (y/n) and export the accepted frames.

Usage:
    uv run python scripts/scan_board.py <recording>.svo2          # once, writes outputs/board_scan/<name>.json
    uv run python scripts/review_candidates.py <recording>.svo2

Shows the unrectified left/right pair with the detected corners, ordered so the next candidate is the one
most different (position, size, tilt) from the frames you already accepted. The map in the corner shows
where accepted boards sit in the image (green) and the current candidate (yellow).

Controls:
    Y / button       accept: saves rectified + unrectified pairs (first accept asks for the output folder)
    N / button       reject
    Left / B         undo the last decision and show that frame again

Decisions are remembered in outputs/board_scan/<name>_review.json, so you can quit and resume.
Frames already extracted into the output folder count as accepted. By default only underwater frames are
offered (water tint below --max-tint; this tank's water is strongly yellow-green).
"""

import argparse
import json
from pathlib import Path

import cv2
import dearpygui.dearpygui as dpg
import numpy as np

from atlantic_salmon_cv.board_scan import BOARD_INNER, load_scan, next_candidate
from atlantic_salmon_cv.paths import DATA_DIR, OUTPUTS_DIR
from atlantic_salmon_cv.zed_io import CorruptedFrame, SvoReader

EYE_W, EYE_H = 800, 450  # preview size per eye
MAP_W, MAP_H = 320, 180  # position map


class Reviewer:
    def __init__(self, svo: Path, max_tint: float, min_sharp_rel: float, export_dir: Path | None):
        self.svo = svo
        scan_path = OUTPUTS_DIR / "board_scan" / f"{svo.stem}.json"
        if not scan_path.exists():
            raise SystemExit(f"No scan for {svo.name}. Run scripts/scan_board.py on it first.")
        data = load_scan(scan_path)
        self.width, self.height = data["width"], data["height"]
        self.by_frame = {r["frame"]: r for r in data["records"] if r.get("left")}
        self.cands = [r for r in self.by_frame.values()
                      if r.get("both") and r.get("tint", 1.0) < max_tint]
        self.min_sharp_rel = min_sharp_rel
        self.state_path = OUTPUTS_DIR / "board_scan" / f"{svo.stem}_review.json"
        self.decisions: dict[int, str] = (
            {int(k): v for k, v in json.loads(self.state_path.read_text()).items()}
            if self.state_path.exists() else {}
        )
        self.history: list[int] = []  # frames decided this session, for undo
        self.export_dir = export_dir
        self._seed_existing()
        self.reader = SvoReader(svo)
        self.current: dict | None = None
        self._pending_export: int | None = None
        self._modal_open = False

    def _seed_existing(self) -> None:
        """Frames already extracted into the export folder count as accepted."""
        if not self.export_dir or not self.export_dir.exists():
            return
        stem = self.svo.stem
        for p in self.export_dir.glob(f"{stem}_*_unrect_left.png"):
            digits = p.name[len(stem) + 1:].split("_")[0]
            if digits.isdigit():
                self.decisions.setdefault(int(digits), "y")

    # ---- state -------------------------------------------------------------------------
    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.decisions))

    def accepted(self) -> list[dict]:
        return [self.by_frame[f] for f, d in self.decisions.items() if d == "y" and f in self.by_frame]

    def remaining(self) -> int:
        pool = [c for c in self.cands if c["frame"] not in self.decisions]
        return len(pool)

    def pick_next(self) -> None:
        self.current = next_candidate(self.cands, self.accepted(), self.decisions.keys(),
                                      self.width, self.height, self.min_sharp_rel)
        self.show()

    # ---- display -----------------------------------------------------------------------
    def show(self) -> None:
        if self.current is None:
            dpg.set_value("info", "No more candidates (all decided, or too close to a decided frame).")
            self._draw_map()
            return
        rec = self.current
        try:
            left, right = self.reader.read_unrectified(rec["frame"])
        except CorruptedFrame:
            self.decisions[rec["frame"]] = "n"
            self.pick_next()
            return
        canvas = np.zeros((EYE_H, EYE_W * 2, 4), np.uint8)
        for n, (img, key) in enumerate(((left, "left"), (right, "right"))):
            scale = min(EYE_W / img.shape[1], EYE_H / img.shape[0])
            small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            corners = (np.array(rec[key], np.float32) * scale).reshape(-1, 1, 2)
            cv2.drawChessboardCorners(small, BOARD_INNER, corners, True)
            h, w = small.shape[:2]
            x0, y0 = n * EYE_W + (EYE_W - w) // 2, (EYE_H - h) // 2
            canvas[y0:y0 + h, x0:x0 + w] = cv2.cvtColor(small, cv2.COLOR_BGR2RGBA)
        canvas[..., 3] = 255
        dpg.set_value("tex", (canvas.astype(np.float32) / 255.0).ravel())
        dpg.set_value("info", (
            f"frame {rec['frame']}  (t = {rec['frame'] / 30:.1f} s)   center ({rec['cx']:.0f}, {rec['cy']:.0f})   "
            f"size {rec['w']:.0f}x{rec['h']:.0f} px   tilt x {rec['tilt_x']:+.2f}  y {rec['tilt_y']:+.2f}   "
            f"rotation {rec['angle']:+.1f} deg   sharpness {rec['sharp']:.0f}"))
        n_acc = sum(d == "y" for d in self.decisions.values())
        n_rej = sum(d == "n" for d in self.decisions.values())
        dpg.set_value("counts", f"accepted {n_acc}   rejected {n_rej}   candidates left {self.remaining()}")
        self._draw_map()

    def _draw_map(self) -> None:
        dpg.delete_item("map", children_only=True)
        dpg.draw_rectangle((0, 0), (MAP_W - 1, MAP_H - 1), color=(120, 120, 120), parent="map")
        sx, sy = MAP_W / self.width, MAP_H / self.height
        for rec in self.accepted():
            x0, y0, x1, y1 = rec["bbox"]
            dpg.draw_rectangle((x0 * sx, y0 * sy), (x1 * sx, y1 * sy), color=(60, 200, 60),
                               fill=(60, 200, 60, 50), parent="map")
        if self.current:
            x0, y0, x1, y1 = self.current["bbox"]
            dpg.draw_rectangle((x0 * sx, y0 * sy), (x1 * sx, y1 * sy), color=(255, 220, 0), thickness=2, parent="map")

    # ---- decisions ---------------------------------------------------------------------
    def decide(self, verdict: str) -> None:
        if self.current is None or self._modal_open:
            return
        frame = self.current["frame"]
        if verdict == "y":
            if self.export_dir is None:
                self._pending_export = frame
                self._modal_open = True
                dpg.show_item("dir_dialog")
                return
            if not self._export(frame):
                return
        self._record(frame, verdict)

    def _record(self, frame: int, verdict: str) -> None:
        self.decisions[frame] = verdict
        self.history.append(frame)
        self._save_state()
        self.pick_next()

    def undo(self) -> None:
        if self._modal_open or not self.history:
            return
        frame = self.history.pop()
        self.decisions.pop(frame, None)
        self._save_state()
        self.current = self.by_frame[frame]
        dpg.set_value("status", f"Undid decision for frame {frame} (files already exported are kept)")
        self.show()

    def _export(self, frame: int) -> bool:
        stem = f"{self.svo.stem}_{frame:06d}"
        try:
            images = {}
            for suffix, (left, right) in (("", self.reader.read(frame)),
                                          ("_unrect", self.reader.read_unrectified(frame))):
                images[self.export_dir / f"{stem}{suffix}_left.png"] = left
                images[self.export_dir / f"{stem}{suffix}_right.png"] = right
        except CorruptedFrame:
            dpg.set_value("status", f"Frame {frame} is corrupted in the recording; not saved")
            return False
        existing = [p for p in images if p.exists()]
        if existing and len(existing) < len(images):
            dpg.set_value("status", f"Frame {frame}: some files already exist, not overwriting ({len(existing)})")
            return False
        for p, img in images.items():
            if not p.exists():
                cv2.imwrite(str(p), img)
        dpg.set_value("status", f"Saved {stem} -> {self.export_dir}")
        return True

    def _on_dir_chosen(self, _sender, app_data) -> None:
        self._modal_open = False
        self.export_dir = Path(app_data["file_path_name"])
        self.export_dir.mkdir(parents=True, exist_ok=True)
        frame, self._pending_export = self._pending_export, None
        if frame is not None and self._export(frame):
            self._record(frame, "y")

    def _on_cancel(self, *_) -> None:
        self._modal_open = False
        self._pending_export = None

    def _on_key(self, _sender, key) -> None:
        if key == dpg.mvKey_Y:
            self.decide("y")
        elif key == dpg.mvKey_N:
            self.decide("n")
        elif key in (dpg.mvKey_B, dpg.mvKey_Left):
            self.undo()

    # ---- UI ----------------------------------------------------------------------------
    def build(self) -> None:
        start = str(self.export_dir or (DATA_DIR if DATA_DIR.exists() else Path.home()))
        with dpg.texture_registry():
            dpg.add_dynamic_texture(EYE_W * 2, EYE_H, np.zeros(EYE_W * 2 * EYE_H * 4, np.float32), tag="tex")
        dpg.add_file_dialog(show=False, modal=True, tag="dir_dialog", width=700, height=450,
                            directory_selector=True, default_path=start,
                            callback=self._on_dir_chosen, cancel_callback=self._on_cancel)
        with dpg.window(tag="main"):
            dpg.add_text(f"{self.svo.name}   (corners shown on the raw/unrectified images)")
            dpg.add_image("tex", width=EYE_W * 2, height=EYE_H)
            with dpg.group(horizontal=True):
                with dpg.group():
                    dpg.add_text("", tag="info")
                    dpg.add_text("", tag="counts")
                    with dpg.group(horizontal=True):
                        dpg.add_button(label="Yes - save (Y)", width=160, height=40, callback=lambda: self.decide("y"))
                        dpg.add_button(label="No (N)", width=160, height=40, callback=lambda: self.decide("n"))
                        dpg.add_button(label="Undo (B / Left)", width=160, height=40, callback=lambda: self.undo())
                    dpg.add_text("", tag="status")
                with dpg.drawlist(MAP_W, MAP_H, tag="map"):
                    pass
        with dpg.handler_registry():
            dpg.add_key_press_handler(callback=self._on_key)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("svo", type=Path)
    p.add_argument("--export-dir", type=Path, default=None,
                   help="output folder (default: asked on the first accept; existing frames there count as accepted)")
    p.add_argument("--max-tint", type=float, default=0.3,
                   help="only offer frames with blue/green below this (underwater here ~0.1-0.15, air 0.7-1.0)")
    p.add_argument("--min-sharp-rel", type=float, default=0.5,
                   help="skip frames blurrier than this x the median sharpness of the candidates")
    args = p.parse_args()

    dpg.create_context()
    rv = Reviewer(args.svo, args.max_tint, args.min_sharp_rel, args.export_dir)
    rv.build()
    dpg.create_viewport(title="Calibration board review", width=EYE_W * 2 + 40, height=EYE_H + 190)
    dpg.setup_dearpygui()
    dpg.set_primary_window("main", True)
    dpg.show_viewport()
    rv.pick_next()
    try:
        while dpg.is_dearpygui_running():
            dpg.render_dearpygui_frame()
    finally:
        rv.reader.close()
        dpg.destroy_context()


if __name__ == "__main__":
    main()
