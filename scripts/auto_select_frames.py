"""Automatically pick calibration frames that spread the board over the image, review them, and export.

Usage:
    uv run python scripts/scan_board.py <recording>.svo2          # once, writes outputs/board_scan/<name>.json
    uv run python scripts/auto_select_frames.py <recording>.svo2
    uv run python scripts/auto_select_frames.py <recording>.svo2 --headless --export-dir data/auto_calib

Window: parameters on the left (change them and press Run), the coverage map and a preview of the selected
frame in the middle, the list of picked frames on the right (tick or untick frames; click one to preview it).
"Export selected" saves rectified + unrectified (`_unrect`) pairs of the ticked frames; the first export asks for a
folder. Existing files are never overwritten. A JSON record of the selection (parameters, coverage stats, and per
frame: order, ticked, gain, position, size, tilt, sharpness, export result) is saved to
outputs/board_scan/<name>_autoselect.json on every run, tick and export, and copied to
<export folder>/<name>_selection.json after an export.

How frames are picked (see atlantic_salmon_cv/board_scan.py `select_frames`): greedy; each step takes the frame
that adds the most image-grid cells without a corner yet (cells far from the image centre count more: edge weight),
plus bonuses for a tilt unlike what is already chosen (tilt diversity), for strongly tilted views (prefer large tilt)
and for a board distance unlike what is chosen (distance weight); frames close in time to a chosen one are skipped;
when new coverage runs out the pick stops, or fills up to the minimum count with the most different frames. Set a
weight to 0 to switch that preference off. Frames come from the scan: board in both eyes, underwater (tint
below the max tint), not blurry.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import dearpygui.dearpygui as dpg
import numpy as np

from atlantic_salmon_cv.board_scan import (BOARD_INNER, corner_cells, coverage_stats, load_scan,
                                           select_frames)
from atlantic_salmon_cv.paths import DATA_DIR, OUTPUTS_DIR
from atlantic_salmon_cv.zed_io import CorruptedFrame, SvoReader

PW, PH = 400, 225   # preview size per eye
MAP_W, MAP_H = 640, 360


class AutoSelect:
    def __init__(self, svo: Path, scan_path: Path | None, export_dir: Path | None):
        self.svo = svo
        scan_path = scan_path or OUTPUTS_DIR / "board_scan" / f"{svo.stem}.json"
        if not scan_path.exists():
            raise SystemExit(f"No scan for {svo.name}. Run scripts/scan_board.py on it first.")
        data = load_scan(scan_path)
        self.width, self.height = data["width"], data["height"]
        self.records = [r for r in data["records"] if r.get("left") and r.get("both")]
        self.export_dir = export_dir
        self.reader: SvoReader | None = None
        self.selected: list[dict] = []     # [{"rec", "gain", "phase"}]
        self.included: set[int] = set()
        self.current: int | None = None
        self._modal_open = False
        self._params: dict = {}
        self.scan_path = scan_path
        self.export_status: dict[int, str] = {}      # frame -> "saved" / "exists" / "corrupted" from the last export
        self.manifest_path = OUTPUTS_DIR / "board_scan" / f"{svo.stem}_autoselect.json"

    # ---- selection ---------------------------------------------------------------------------------------
    def candidates(self, max_tint: float) -> list[dict]:
        return [r for r in self.records if r.get("tint", 1.0) < max_tint]

    def run(self, p: dict) -> None:
        self._params = p
        cands = self.candidates(p["max_tint"])
        self.selected = select_frames(
            cands, self.width, self.height, n_max=p["n_max"], n_min=p["n_min"], grid_cols=p["grid_cols"],
            min_new_cells=p["min_new_cells"], tilt_weight=p["tilt_weight"], tilt_mag_weight=p["tilt_mag_weight"],
            scale_weight=p["scale_weight"], edge_weight=p["edge_weight"], min_gap=p["min_gap"],
            min_sharp_rel=p["min_sharp_rel"])
        self.included = {s["rec"]["frame"] for s in self.selected}
        self.current = self.selected[0]["rec"]["frame"] if self.selected else None
        self._cands = cands

    def stats(self) -> dict:
        p = self._params
        inc = [s["rec"] for s in self.selected if s["rec"]["frame"] in self.included]
        sel = coverage_stats(inc, self.width, self.height, p["grid_cols"]) if inc else {"area_frac": 0, "cells": 0, "cells_total": 1}
        allc = coverage_stats(self._cands, self.width, self.height, p["grid_cols"]) if self._cands else {"area_frac": 0, "cells": 0}
        return {"sel": sel, "all": allc, "n_cands": len(self._cands), "n_inc": len(inc)}

    def manifest(self) -> dict:
        """Everything needed to reproduce / audit the selection (corner lists stay in the scan JSON)."""
        st = self.stats() if self._params else {}
        keys = ("cx", "cy", "w", "h", "tilt_x", "tilt_y", "angle", "sharp", "tint", "bbox")
        return {
            "svo": self.svo.name, "scan": str(self.scan_path), "created": datetime.now().isoformat(timespec="seconds"),
            "export_dir": str(self.export_dir) if self.export_dir else None,
            "params": self._params,
            "stats": st,
            "frames": [{"order": i, "frame": s["rec"]["frame"], "included": s["rec"]["frame"] in self.included,
                        "gain_cells": s["gain"], "phase": s["phase"], "exported": self.export_status.get(s["rec"]["frame"]),
                        **{k: s["rec"][k] for k in keys if k in s["rec"]}}
                       for i, s in enumerate(self.selected, 1)],
        }

    def save_manifest(self) -> None:
        """outputs/board_scan/<name>_autoselect.json always; a copy in the export folder once there is one."""
        text = json.dumps(self.manifest(), indent=2)
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(text)
        if self.export_dir is not None and self.export_status:
            self.export_dir.mkdir(parents=True, exist_ok=True)
            (self.export_dir / f"{self.svo.stem}_selection.json").write_text(text)

    def summary(self) -> str:
        st = self.stats()
        sel, allc = st["sel"], st["all"]
        ph = {k: sum(1 for s in self.selected if s["phase"] == k) for k in ("coverage", "fill")}
        inc = [s["rec"] for s in self.selected if s["rec"]["frame"] in self.included]
        if inc:
            dist = [np.hypot(r["cx"] - self.width / 2, r["cy"] - self.height / 2) for r in inc]
            tilt_txt = ("\n" f"ticked frames: mean distance of the board from the image centre {np.mean(dist):.0f} px (max {np.max(dist):.0f}); "
                        f"tilt up to {max(abs(r['tilt_x']) for r in inc):.3f} left/right, {max(abs(r['tilt_y']) for r in inc):.3f} up/down "
                        f"(candidates: {max(abs(r['tilt_x']) for r in self._cands):.3f} / {max(abs(r['tilt_y']) for r in self._cands):.3f}); "
                        f"{sum(np.hypot(r['tilt_x'], r['tilt_y']) > 0.03 for r in inc)} with tilt > 0.03")
        else:
            tilt_txt = ""
        return (f"{st['n_inc']} of {len(self.selected)} picked frames ticked "
                f"({ph['coverage']} coverage picks, {ph['fill']} fill picks) from {st['n_cands']} candidates\n"
                f"image area covered by the boards: {sel['area_frac']:.1%} (all candidates together: {allc['area_frac']:.1%})\n"
                f"grid cells with a corner: {sel['cells']} of {allc['cells']} reachable ({sel['cells'] / max(allc['cells'], 1):.0%}), {sel['cells_total']} cells in the grid"
                + tilt_txt)

    # ---- UI refresh ---------------------------------------------------------------------------------------
    def refresh(self) -> None:
        self.save_manifest()
        dpg.set_value("summary", self.summary())
        dpg.set_value("export_btn_label", f"Export selected ({len(self.included)})")
        dpg.configure_item("export_btn", label=f"Export selected ({len(self.included)})")
        self._rebuild_list()
        self._draw_map()
        self._show_preview()

    def _rebuild_list(self) -> None:
        dpg.delete_item("list", children_only=True)
        for i, s in enumerate(self.selected, 1):
            r = s["rec"]
            with dpg.group(horizontal=True, parent="list"):
                dpg.add_checkbox(default_value=r["frame"] in self.included, callback=self._on_tick, user_data=r["frame"])
                dpg.add_selectable(
                    label=(f"{i:2d}  frame {r['frame']}  +{s['gain']} cells ({s['phase'][0]})  "
                           f"x{r['cx']:.0f} y{r['cy']:.0f}  w{r['w']:.0f}  tilt {r['tilt_x']:+.2f}/{r['tilt_y']:+.2f}"),
                    default_value=r["frame"] == self.current, callback=self._on_pick, user_data=r["frame"])

    def _draw_map(self) -> None:
        dpg.delete_item("map", children_only=True)
        sx, sy = MAP_W / self.width, MAP_H / self.height
        dpg.draw_rectangle((0, 0), (MAP_W - 1, MAP_H - 1), color=(120, 120, 120), parent="map")
        p = self._params
        rows = max(1, round(p["grid_cols"] * self.height / self.width))
        cw, ch = MAP_W / p["grid_cols"], MAP_H / rows
        covered: set[int] = set()
        for s in self.selected:
            if s["rec"]["frame"] in self.included:
                covered |= corner_cells(s["rec"], self.width, self.height, p["grid_cols"])
        for c in covered:
            gy, gx = divmod(c, p["grid_cols"])
            dpg.draw_rectangle((gx * cw, gy * ch), ((gx + 1) * cw, (gy + 1) * ch), color=(0, 0, 0, 0),
                               fill=(60, 200, 60, 70), parent="map")
        for rec in self._cands:            # every candidate as a faint dot
            dpg.draw_circle((rec["cx"] * sx, rec["cy"] * sy), 1.5, color=(150, 150, 150, 120), fill=(150, 150, 150, 120), parent="map")
        for s in self.selected:
            r = s["rec"]
            x0, y0, x1, y1 = r["bbox"]
            on = r["frame"] in self.included
            dpg.draw_rectangle((x0 * sx, y0 * sy), (x1 * sx, y1 * sy), thickness=1,
                               color=(60, 200, 60) if on else (200, 80, 80), parent="map")
        if self.current is not None:
            cur = next((s["rec"] for s in self.selected if s["rec"]["frame"] == self.current), None)
            if cur:
                x0, y0, x1, y1 = cur["bbox"]
                dpg.draw_rectangle((x0 * sx, y0 * sy), (x1 * sx, y1 * sy), thickness=3, color=(255, 220, 0), parent="map")

    def _show_preview(self) -> None:
        canvas = np.zeros((PH, PW * 2, 4), np.uint8)
        canvas[..., 3] = 255
        rec = next((s["rec"] for s in self.selected if s["rec"]["frame"] == self.current), None)
        if rec is not None:
            if self.reader is None:
                self.reader = SvoReader(self.svo)
            try:
                eyes = self.reader.read_unrectified(rec["frame"])
            except CorruptedFrame:
                eyes = None
            if eyes is not None:
                for n, (img, key) in enumerate(zip(eyes, ("left", "right"))):
                    scale = min(PW / img.shape[1], PH / img.shape[0])
                    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    cv2.drawChessboardCorners(small, BOARD_INNER, (np.array(rec[key], np.float32) * scale).reshape(-1, 1, 2), True)
                    h, w = small.shape[:2]
                    canvas[(PH - h) // 2:(PH - h) // 2 + h, n * PW:n * PW + w, :3] = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            dpg.set_value("preview_info", f"frame {rec['frame']}  ({rec['frame'] / 30:.1f} s)   centre ({rec['cx']:.0f}, {rec['cy']:.0f})   "
                                          f"size {rec['w']:.0f}x{rec['h']:.0f} px   tilt {rec['tilt_x']:+.2f}/{rec['tilt_y']:+.2f}   sharpness {rec['sharp']:.0f}")
        else:
            dpg.set_value("preview_info", "nothing selected")
        dpg.set_value("tex", (canvas.astype(np.float32) / 255.0).ravel())

    # ---- callbacks ----------------------------------------------------------------------------------------
    def _read_params(self) -> dict:
        return {k: dpg.get_value(k) for k in DEFAULTS}

    def _on_run(self, *_) -> None:
        p = self._read_params()
        if p["n_min"] > p["n_max"]:
            dpg.set_value("status", "min frames cannot exceed max frames")
            return
        self.run(p)
        dpg.set_value("status", f"Ran with {p}")
        self.refresh()

    def _on_tick(self, sender, value, frame) -> None:
        (self.included.add if value else self.included.discard)(frame)
        self.save_manifest()
        dpg.set_value("summary", self.summary())
        dpg.configure_item("export_btn", label=f"Export selected ({len(self.included)})")
        self._draw_map()

    def _on_pick(self, sender, value, frame) -> None:
        self.current = frame
        for item in dpg.get_item_children("list", 1):       # single selection: untick other rows' selectable
            row = dpg.get_item_children(item, 1)
            if len(row) > 1 and dpg.get_item_user_data(row[1]) != frame:
                dpg.set_value(row[1], False)
            elif len(row) > 1:
                dpg.set_value(row[1], True)
        self._draw_map()
        self._show_preview()

    def _on_export(self, *_) -> None:
        if not self.included or self._modal_open:
            return
        if self.export_dir is None:
            self._modal_open = True
            dpg.show_item("dir_dialog")
            return
        self._export()

    def _export(self) -> None:
        if self.reader is None:
            self.reader = SvoReader(self.svo)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        saved = exists = bad = 0
        for f in sorted(self.included):
            try:
                res = self.reader.export_png_pairs(f, self.export_dir)
            except CorruptedFrame:
                bad += 1
                continue
            self.export_status[f] = res
            saved += res == "saved"
            exists += res == "exists"
        for f in self.included:
            self.export_status.setdefault(f, "corrupted")
        self.save_manifest()
        dpg.set_value("status", f"Exported to {self.export_dir}: {saved} saved, {exists} already there (skipped), {bad} corrupted; "
                                f"selection.json written")

    def _on_dir_chosen(self, _sender, app_data) -> None:
        self._modal_open = False
        self.export_dir = Path(app_data["file_path_name"])
        self._export()

    def _on_cancel(self, *_) -> None:
        self._modal_open = False

    # ---- UI -----------------------------------------------------------------------------------------------
    def build(self, defaults: dict) -> None:
        start = str(self.export_dir or (DATA_DIR if DATA_DIR.exists() else Path.home()))
        with dpg.texture_registry():
            dpg.add_dynamic_texture(PW * 2, PH, np.zeros(PW * 2 * PH * 4, np.float32), tag="tex")
        dpg.add_file_dialog(show=False, modal=True, tag="dir_dialog", width=700, height=450, directory_selector=True,
                            default_path=start, callback=self._on_dir_chosen, cancel_callback=self._on_cancel)
        with dpg.window(tag="main"):
            dpg.add_text(f"{self.svo.name}   ({len(self.records)} frames with the board in both eyes in the scan)")
            with dpg.group(horizontal=True):
                with dpg.child_window(width=300, height=-1):
                    dpg.add_text("Parameters", color=(150, 200, 255))
                    dpg.add_input_int(label="max frames", tag="n_max", default_value=defaults["n_max"], width=120)
                    dpg.add_input_int(label="min frames", tag="n_min", default_value=defaults["n_min"], width=120)
                    dpg.add_slider_int(label="grid columns", tag="grid_cols", default_value=defaults["grid_cols"], min_value=8, max_value=64, width=120)
                    dpg.add_input_int(label="stop below N new cells", tag="min_new_cells", default_value=defaults["min_new_cells"], width=120)
                    dpg.add_input_float(label="edge weight (0 = off)", tag="edge_weight", default_value=defaults["edge_weight"], width=120, format="%.2f")
                    dpg.add_input_float(label="tilt diversity weight", tag="tilt_weight", default_value=defaults["tilt_weight"], width=120, format="%.2f")
                    dpg.add_input_float(label="prefer large tilt weight", tag="tilt_mag_weight", default_value=defaults["tilt_mag_weight"], width=120, format="%.2f")
                    dpg.add_input_float(label="distance (size) weight", tag="scale_weight", default_value=defaults["scale_weight"], width=120, format="%.2f")
                    dpg.add_input_int(label="min gap (frames)", tag="min_gap", default_value=defaults["min_gap"], width=120)
                    dpg.add_input_float(label="max water tint", tag="max_tint", default_value=defaults["max_tint"], width=120, format="%.2f")
                    dpg.add_input_float(label="min sharpness (x median)", tag="min_sharp_rel", default_value=defaults["min_sharp_rel"], width=120, format="%.2f")
                    dpg.add_button(label="Run selection", width=-1, height=36, callback=self._on_run)
                    dpg.add_separator()
                    dpg.add_text("", tag="summary", wrap=280)
                    dpg.add_text("", tag="status", wrap=280, color=(180, 180, 180))
                with dpg.child_window(width=PW * 2 + 20, height=-1):
                    dpg.add_text("Coverage: green cells = a corner there; green boxes = ticked picks, red = unticked, yellow = current; grey dots = every candidate", wrap=PW * 2)
                    with dpg.drawlist(MAP_W, MAP_H, tag="map"):
                        pass
                    dpg.add_text("", tag="preview_info", wrap=PW * 2)
                    dpg.add_image("tex", width=PW * 2, height=PH)
                with dpg.child_window(width=-1, height=-1):
                    dpg.add_text("Picked frames (tick = include; click = preview)", color=(150, 200, 255))
                    dpg.add_text("", tag="export_btn_label", show=False)
                    dpg.add_button(label="Export selected", tag="export_btn", width=-1, height=36, callback=self._on_export)
                    with dpg.child_window(tag="list", height=-1):
                        pass


DEFAULTS = {"n_max": 40, "n_min": 20, "grid_cols": 32, "min_new_cells": 3, "tilt_weight": 2.0,
            "tilt_mag_weight": 1.0, "scale_weight": 1.0, "edge_weight": 2.0,
            "min_gap": 30, "max_tint": 0.3, "min_sharp_rel": 0.5}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("svo", type=Path)
    p.add_argument("--scan", type=Path, default=None, help="scan JSON (default: outputs/board_scan/<name>.json)")
    p.add_argument("--export-dir", type=Path, default=None, help="output folder (default: asked on the first export)")
    p.add_argument("--headless", action="store_true", help="no window: select with the options below, print a summary, export")
    for k, v in DEFAULTS.items():
        p.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = p.parse_args()
    params = {k: getattr(args, k) for k in DEFAULTS}

    app = AutoSelect(args.svo, args.scan, args.export_dir)
    if args.headless:
        app.run(params)
        print(app.summary())
        print("frames:", [s["rec"]["frame"] for s in app.selected])
        if args.export_dir:
            app.reader = SvoReader(args.svo)
            args.export_dir.mkdir(parents=True, exist_ok=True)
            for f in sorted(app.included):
                app.export_status[f] = app.reader.export_png_pairs(f, args.export_dir)
            res = list(app.export_status.values())
            print(f"exported to {args.export_dir}: {res.count('saved')} saved, {res.count('exists')} already there")
            app.reader.close()
        app.save_manifest()
        print("selection JSON:", app.manifest_path)
        return

    dpg.create_context()
    app.build(params)
    dpg.create_viewport(title="Automatic frame selection", width=1500, height=860)
    dpg.setup_dearpygui()
    dpg.set_primary_window("main", True)
    dpg.show_viewport()
    app.run(params)
    app.refresh()
    try:
        while dpg.is_dearpygui_running():
            dpg.render_dearpygui_frame()
    finally:
        if app.reader:
            app.reader.close()
        dpg.destroy_context()


if __name__ == "__main__":
    main()
