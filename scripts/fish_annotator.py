"""Fix up the model's fish skeletons on a recording, and confirm your VR labels, one frame at a time.

    uv run --group train python scripts/fish_annotator.py [--svo rec.svo2] [--weights outputs/fishnet/fishnet_main_1f.pt]
                                                          [--calibration file.yml] [--depth-mode NEURAL_PLUS] [--start]

Pick a recording, weights, calibration and depth mode (the weights' own recording, calibration and depth mode are the defaults),
press Start session. The tool imports your VR labels for that recording, scans it with the model in the background (every
5th frame) and builds a list of frames to go through: your VR frames, frames where the model sees a fish (about a second
apart), and one probe per second of otherwise empty video (the frame the model is least sure is empty). The list grows while
the scan runs. Everything is saved to outputs/annotator/<recording>__<calibration>__<depth mode>.json after every decision;
reopening the same recording continues where you left off. docs/fish-annotator.md has the details.

Left: the frame, with the skeleton as draggable points (this view sets the point's position in the image).
Right: the point cloud from above, x to the right and distance up (this view sets its x and z).
Hover a point to highlight it, click-drag to move it. Both views update while you drag. Dragging a point counts as reviewing
the frame. The bar under the views shows every frame in the list (grey: not reviewed, green: confirmed, blue: empty,
orange: needs VR); click it to jump.

    A / D            previous / next unreviewed frame          Shift + A / D   previous / next frame in the list
    Space            the prediction is right: confirm and go to the next unreviewed frame
    E                no fish here: mark empty and go on         Q   send to VR (bad read, or a fish the model missed) and go on
    Z / X            undo / redo (takes you back to the frame)  Mouse wheel over a view: zoom
"""

import argparse
import copy
import queue
import sys
import threading
from collections import OrderedDict, deque
from pathlib import Path

import cv2
import dearpygui.dearpygui as dpg
import numpy as np

from atlantic_salmon_cv import annot_view as av
from atlantic_salmon_cv import review_store as rs
from atlantic_salmon_cv.fish_model import decode, fork_length_mm, infer, load_checkpoint
from atlantic_salmon_cv.paths import DATA_DIR, OUTPUTS_DIR
from atlantic_salmon_cv.zed_io import CorruptedFrame, SvoReader

PW, PH = 800, 450
STRIP_W, STRIP_H = 2 * PW + 8, 30
SCAN_STRIDE = 5
CACHE_FRAMES = 24
DEPTH_MODES = ("NEURAL_PLUS", "NEURAL", "NEURAL_LIGHT", "ULTRA", "QUALITY", "PERFORMANCE")
FRAME_STATUS = (255, 220, 120)
_UNSET = object()


def to_texture(img_rgb: np.ndarray) -> np.ndarray:
    return (np.dstack([img_rgb, np.full(img_rgb.shape[:2], 255, np.uint8)]).astype(np.float32) / 255).ravel()


# ---- background thread: owns the recording, serves frames and scans with the model ---------------------------------------------
class Backend:
    def __init__(self):
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.out: queue.Queue = queue.Queue()
        self.open_req = None
        self.want: list[int] = []                      # frames to load for viewing, most urgent first
        self.cache: OrderedDict[int, dict] = OrderedDict()
        self.reader = self.model = self.cfg = self.scan = None
        self.todo: deque = deque()
        self.total = 0
        self.stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def open(self, svo, calibration, depth_mode, weights, key):
        with self.lock:
            self.open_req, self.want, self.cache = (svo, calibration, depth_mode, weights, key), [], OrderedDict()
        self.wake.set()

    def request(self, frames):
        with self.lock:
            self.want = [f for f in frames if f not in self.cache]
        self.wake.set()

    def get(self, idx):
        with self.lock:
            return self.cache.get(idx)

    def _frame(self, idx, keep=True):
        """(rgb, depth, K) of a frame, from the cache of frames you are looking at if it is there; raises CorruptedFrame.
        keep=False (the scan) reads without adding to that cache, so scanning never pushes out the frames you are about to see."""
        with self.lock:
            hit = self.cache.get(idx)
        if hit is None:
            try:
                rgb, _ = self.reader.read(idx)
                hit = dict(rgb=rgb, depth=self.reader.read_depth(idx), K=self.K)
            except CorruptedFrame:
                hit = dict(bad=True)
            if keep:
                with self.lock:
                    self.cache[idx] = hit
                    while len(self.cache) > CACHE_FRAMES:
                        self.cache.popitem(last=False)
        if hit.get("bad"):
            raise CorruptedFrame(str(idx))
        return hit

    def _run(self):
        while not self.stop:
            job = None
            with self.lock:
                if self.open_req is not None:
                    job, self.open_req = ("open", self.open_req), None
                elif self.reader is not None and self.want:
                    job = ("view", self.want.pop(0))
                elif self.reader is not None and self.model is not None and self.todo:
                    job = ("scan", self.todo.popleft())
            if job is None:
                self.wake.wait(0.2)
                self.wake.clear()
                continue
            try:
                if job[0] == "open":
                    self._open(*job[1])
                elif job[0] == "view":
                    try:
                        self._frame(job[1])
                    except CorruptedFrame:
                        pass
                    self.out.put(("frame", job[1]))
                else:
                    self._scan_one(job[1])
            except BaseException as e:                       # SystemExit too: the SDK import raises it when pyzed is missing
                self.out.put(("error", f"{type(e).__name__}: {e}"))
        if self.reader is not None:
            self.reader.close()

    def _open(self, svo, calibration, depth_mode, weights, key):
        if self.reader is not None:
            self.reader.close()
            self.reader = None
        self.out.put(("status", f"opening {Path(svo).name} (depth mode {depth_mode}; the first NEURAL run on a machine can take minutes)..."))
        self.reader = SvoReader(svo, calibration_file=calibration, depth_mode=depth_mode)
        rk = self.reader.calibration()["rectified"]["left"]
        self.K = np.array([rk[k] for k in ("fx", "fy", "cx", "cy")], np.float64)
        self.out.put(("status", f"loading {Path(weights).name}..."))
        self.model, self.cfg = load_checkpoint(weights)
        self.total = self.reader.num_frames
        self.scan = rs.ScanCache(rs.REVIEW_DIR / f"{key}.scan.json", rs.weights_id(weights), SCAN_STRIDE)
        with self.lock:
            self.todo = deque(self.scan.todo(self.total))
        meta = dict(width=int(self.reader.width), height=int(self.reader.height), fps=float(self.reader.fps), num_frames=int(self.total),
                    K=dict(zip(("fx", "fy", "cx", "cy"), map(float, self.K))))
        self.out.put(("opened", meta))

    def _scan_one(self, idx):
        T, gap = self.cfg["arch"].get("frames", 1), self.cfg["input"].get("frame_gap", 1)
        rgbs, depths = [], []
        for k in range(T - 1, -1, -1):                         # oldest first
            f = self._frame(max(0, idx - gap * k), keep=False)
            rgbs.append(f["rgb"]); depths.append(f["depth"])
        pred = infer(self.model, self.cfg, rgbs, depths, self.K)
        self.scan.add(idx, float(pred.heat.max()), decode(pred, rs.STORE_THR))
        done = self.total // SCAN_STRIDE + 1 - len(self.todo)
        if self.scan.dirty >= 100 or not self.todo:
            self.scan.save()
        if self.scan.dirty == 0 or done % 25 == 0:
            self.out.put(("scan", done, self.total // SCAN_STRIDE + 1))

    def close(self):
        self.stop = True
        self.wake.set()
        self.thread.join(timeout=15)
        if self.scan is not None and self.scan.dirty:
            self.scan.save()


# ---- the application ----------------------------------------------------------------------------------------------------------
class App:
    def __init__(self, args):
        self.be = Backend()
        self.args = args
        self.svo, self.weights, self.calib, self.mode = args.svo, args.weights, args.calibration, args.depth_mode or "NEURAL_PLUS"
        self.rf: rs.ReviewFile | None = None
        self.key = None
        self.items: list = []
        self.pos = 0
        self.cur = None                                   # frame index shown
        self.fish: list = []                              # editable skeletons of the current frame: (6, 3) arrays
        self.scores: list = []
        self.sel = 0
        self.hover = None                                 # (fish, keypoint, panel)
        self.drag = None
        self.was_down = False
        self.undo, self.redo = [], []
        self.views = None                                 # rgb view, top-down window
        self.mul = dict(rgb=1.0, td=1.0)
        self.cloud = None
        self.cloud_idx = None
        self.dirty_img = self.dirty_over = False
        self.scan_done = (0, 0)
        self.modal = False
        self.frames_drawn = 0
        self.last_rebuild_scan = 0
        self.session_open = False

    # ---- helpers ----
    @property
    def K(self):
        return self.be.K

    def states(self):
        return [self.rf.state(i) for i, _ in self.items]

    def status(self, text, color=FRAME_STATUS):
        dpg.set_value("status", text)
        dpg.configure_item("status", color=color)

    def params(self):
        return dict(thr=dpg.get_value("thr"), dedup_mm=dpg.get_value("dedup"), spacing=int(dpg.get_value("spacing")), probe_every=int(dpg.get_value("probe")))

    # ---- session ----
    def start_session(self):
        missing = [n for n, v in (("recording", self.svo), ("weights", self.weights)) if not v]
        if missing:
            self.status("choose a " + " and a ".join(missing) + " first", (255, 120, 120))
            return
        self.key = rs.source_key(self.svo, self.calib, self.mode)
        self.session_open = False
        self.be.open(Path(self.svo), Path(self.calib) if self.calib else None, self.mode, Path(self.weights), self.key)

    def on_opened(self, meta):
        self.rf = rs.ReviewFile.create(self.svo, self.calib, self.mode, meta)
        if dpg.get_value("import_vr"):
            c = self.rf.import_vr(log=lambda m: None)
            self.status(f"imported {c['new']} VR frames from {len(c['sessions'])} session(s)")
        self.rf.save()
        self.session_open = True
        self.undo, self.redo, self.cur = [], [], None
        self.rebuild(None)
        if self.items:
            first = rs.next_index(self.states(), -1, +1, True)
            self.goto(first if first is not None else 0)
        else:
            self.status("no frames in the list yet: the scan is running")

    def rebuild(self, keep):
        scan = dict(self.be.scan.frames) if self.be.scan else {}
        self.items = rs.build_list(self.rf.frames, scan, self.be.total, **self.params())
        self.last_rebuild_scan = len(scan)
        if keep is not None:
            where = [i for i, (f, _) in enumerate(self.items) if f == keep]
            self.pos = where[0] if where else min(self.pos, max(len(self.items) - 1, 0))
        self.dirty_over = True
        self.draw_strip()

    def frame_of(self, pos):
        return self.items[pos][0]

    # ---- navigation ----
    def goto(self, pos):
        if not self.items:
            return
        self.pos = int(np.clip(pos, 0, len(self.items) - 1))
        idx, kind = self.items[self.pos]
        self.cur = idx
        near = [self.pos + s for s in (1, 2, -1, 3) if 0 <= self.pos + s < len(self.items)]
        up = []
        p = self.pos
        for _ in range(3):
            p = rs.next_index(self.states(), p, +1, True)
            if p is None:
                break
            up.append(p)
        self.be.request([idx] + [self.frame_of(i) for i in dict.fromkeys(up + near)])
        self.load_frame()

    def step(self, direction, unreviewed):
        if not self.items:
            return
        n = rs.next_index(self.states(), self.pos, direction, unreviewed)
        if n is None:
            self.status("no more unreviewed frames that way" if unreviewed else "end of the list", (255, 170, 110))
        else:
            self.goto(n)

    def load_frame(self):
        """Working copy of the current frame's skeletons, then the pictures if the frame has been read."""
        idx, kind = self.items[self.pos]
        rec = self.rf.get(idx)
        if rec is not None:
            self.fish = [np.array(f["kps"], np.float64) for f in rec["fish"]]
            self.scores = [f.get("score") for f in rec["fish"]]
        else:
            p = self.params()
            dets = rs.detections(self.be.scan.frames if self.be.scan else {}, idx, p["thr"], p["dedup_mm"])
            self.fish, self.scores = [P.copy() for P, _ in dets], [s for _, s in dets]
        self.sel = int(np.argmax([s or 0 for s in self.scores])) if self.fish else 0
        self.hover, self.drag = None, None
        self.mul = dict(rgb=1.0, td=1.0)
        self.refresh()

    def refresh(self):
        """Redraw the pictures of the current frame (when its data is in), the status and the bar."""
        fr = self.be.get(self.cur)
        if fr is None or fr.get("bad"):
            self.update_status(fr)
            return
        idx, kind = self.items[self.pos]
        if self.cloud_idx != idx:
            self.cloud, self.cloud_idx = av.build_cloud(fr["rgb"], fr["depth"], self.K), idx
        self.set_views()
        self.update_status(fr)
        lines =[f"fish {i + 1}{'  <' if i == self.sel else ''}: fork {fork_length_mm(P) / 10:.1f} cm | mean depth {P[:, 2].mean() / 1000:.2f} m" +
                 (f" | score {s:.2f}" if s is not None else "") for i, (P, s) in enumerate(zip(self.fish, self.scores))]
        dpg.set_value("fish_txt", "\n".join(lines) if lines else ("no fish here" if kind != "probe" else "probe: no fish predicted. E = no fish, Q = there is one (send to VR)"))
        self.draw_strip()

    def update_status(self, fr="unset"):
        """The line above the views: where you are in the list, the scan progress and the decisions so far."""
        if self.cur is None or not self.items:
            return
        fr = self.be.get(self.cur) if isinstance(fr, str) else fr
        idx, kind = self.items[self.pos]
        head = f"frame {idx} ({idx / (self.rf.meta.get('fps') or 30):.1f} s) | {kind} | {self.rf.state(idx)}"
        if fr is None or fr.get("bad"):
            self.status(head + " | " + ("this frame is corrupted in the recording (Q sends it to the VR list)" if fr else "loading..."))
            return
        c, sc = self.rf.counts(), self.scan_done
        self.status(f"{head} | list {self.pos + 1}/{len(self.items)}, {self.states().count('unreviewed')} unreviewed | scan {sc[0]}/{sc[1]} | "
                    f"confirmed {c['confirmed']}, empty {c['empty']}, needs VR {c['needs_vr']}", (200, 220, 255))

    def set_views(self):
        fr = self.be.get(self.cur)
        P = self.fish[self.sel] if self.fish else None
        zoom = dpg.get_value("zoom")
        h, w = fr["rgb"].shape[:2]
        uv = av.project(P, self.K) if P is not None else None
        self.views = dict(rgb=av.rgb_view(uv, w, h, PW, PH, zoom, self.mul["rgb"]), td=av.topdown_view(P, PW, PH, zoom, self.mul["td"], dpg.get_value("band")))
        dpg.set_value("tex_rgb", to_texture(av.rgb_panel(fr["rgb"], self.views["rgb"], PW, PH)))
        dpg.set_value("tex_td", to_texture(av.render_topdown(*self.cloud, self.views["td"], PW, PH)))
        self.dirty_over = True
        self.frames_drawn += 1

    def draw_strip(self):
        dpg.set_value("tex_strip", to_texture(av.strip_image(self.states(), self.pos, STRIP_W, STRIP_H)))

    # ---- drawing the skeletons over both views ----
    def screens(self, panel):
        if panel == "rgb":
            return [av.to_screen_rgb(av.project(P, self.K), self.views["rgb"]) for P in self.fish]
        return [av.to_screen_td(P, self.views["td"], PW, PH) for P in self.fish]

    def draw_overlays(self):
        for panel, layer in (("rgb", "l_rgb"), ("td", "l_td")):
            dpg.delete_item(layer, children_only=True)
            if self.views is None:
                continue
            for fi, S in enumerate(self.screens(panel)):
                sel = fi == self.sel
                a = 255 if sel else 120
                pts = [tuple(float(c) for c in p) for p in S]
                for p, q in zip(pts[:-1], pts[1:]):
                    dpg.draw_line(p, q, color=(255, 230, 0, a if not self.drag else a // 2), thickness=3.0 if sel else 2.0, parent=layer)
                for k, p in enumerate(pts):
                    col = av.KP_RGB[k]
                    if self.drag and self.drag["fi"] == fi and self.drag["k"] == k:
                        dpg.draw_circle(p, 10, color=(*col, 230), fill=(*col, 30), thickness=2.0, parent=layer)       # see-through while held
                    elif self.hover and self.hover[:2] == (fi, k):
                        dpg.draw_circle(p, 9, color=(255, 255, 255, 255), fill=(*col, 255), thickness=2.0, parent=layer)
                        dpg.draw_text((p[0] + 12, p[1] - 8), rs.KEYPOINTS[k], color=(255, 255, 255, 255), size=15, parent=layer)
                    else:
                        dpg.draw_circle(p, 5.5, color=(0, 0, 0, a), fill=(*col, a), thickness=1.5, parent=layer)
                if panel == "rgb" and len(pts):
                    org = (pts[0][0] - 30, pts[0][1] - 24)
                    txt = f"{fork_length_mm(self.fish[fi]) / 10:.1f} cm"
                    dpg.draw_text((org[0] + 1, org[1] + 1), txt, color=(0, 0, 0, 255), size=19, parent=layer)
                    dpg.draw_text(org, txt, color=(255, 255, 255, a), size=19, parent=layer)
        self.dirty_over = False

    # ---- mouse ----
    def mouse(self, panel):
        m = np.array(dpg.get_mouse_pos(local=False), float) - np.array(dpg.get_item_rect_min("dl_rgb" if panel == "rgb" else "dl_td"), float)
        return m

    def mouse_tick(self):
        if self.modal or not self.session_open or self.views is None or self.cur is None:
            return
        down = dpg.is_mouse_button_down(0)
        if self.drag is None:
            hovered, best = None, None
            for panel in ("rgb", "td"):
                m = self.mouse(panel)
                if 0 <= m[0] < PW and 0 <= m[1] < PH and self.fish:
                    best = av.nearest_keypoint(self.screens(panel), m)
                    hovered = (*best, panel) if best else None
                    break
            if hovered != self.hover:
                self.hover, self.dirty_over = hovered, True
            if down and not self.was_down and self.hover:
                fi, k, panel = self.hover
                self.drag = dict(fi=fi, k=k, panel=panel, before=copy.deepcopy(self.rf.get(self.cur)), moved=False, sel_before=self.sel)
                self.sel = fi
                self.dirty_over = True
        elif down:
            d = self.drag
            m = self.mouse(d["panel"])
            P = self.fish[d["fi"]][d["k"]]
            if d["panel"] == "rgb":
                new = av.drag_rgb(P, av.from_screen_rgb(m, self.views["rgb"]), self.K)
            else:
                X, Z = av.from_screen_td(m, self.views["td"], PW, PH)
                new = av.drag_topdown(P, X, Z, self.K, bool(dpg.get_value("depth_only")))
            if np.abs(new - P).max() > 0.05:
                self.fish[d["fi"]][d["k"]] = new
                d["moved"] = True
                self.dirty_over = True
        else:                                                   # released
            d, self.drag, self.dirty_over = self.drag, None, True
            if d["moved"]:
                self.decide("confirmed", reason=None, before=d["before"], advance=False)
            if self.sel != d["sel_before"]:
                self.set_views()
        self.was_down = down
        if self.dirty_over:
            self.draw_overlays()

    def on_wheel(self, _s, delta):
        if self.modal or self.views is None:
            return
        for panel in ("rgb", "td"):
            m = self.mouse(panel)
            if 0 <= m[0] < PW and 0 <= m[1] < PH:
                self.mul[panel] = float(np.clip(self.mul[panel] * 1.15 ** delta, 0.3, 12.0))
                self.set_views()
                return

    def on_strip_click(self):
        if self.items and dpg.is_item_hovered("dl_strip"):
            x = dpg.get_mouse_pos(local=False)[0] - dpg.get_item_rect_min("dl_strip")[0]
            self.goto(av.pos_from_x(x, len(self.items), STRIP_W))

    # ---- decisions, undo ----
    def decide(self, state, reason, before=_UNSET, advance=True):
        """Record a decision for the current frame (with the skeletons as they are now), keep it for undo, save."""
        idx, kind = self.items[self.pos]
        before = copy.deepcopy(self.rf.get(idx)) if before is _UNSET else before
        origin = (before or {}).get("origin", kind)
        fish = list(zip(self.fish, self.scores)) if state != "empty" else []
        if state == "empty":
            self.fish, self.scores = [], []
        after = rs.new_record(state, origin, fish, reason)
        self.rf.set(idx, after)
        self.rf.save()
        self.undo.append((idx, before, copy.deepcopy(after)))
        self.redo.clear()
        self.rebuild(idx)
        if advance:
            self.step(+1, True)
        else:
            self.refresh()

    def mark(self, what):
        if self.modal or not self.session_open or not self.items or self.cur is None:
            return
        kind = self.items[self.pos][1]
        if what == "confirm":
            self.decide("confirmed" if self.fish else "empty", None)
        elif what == "empty":
            self.decide("empty", None)
        else:
            self.decide("needs_vr", "fish here" if kind == "probe" else "bad read")

    def move_history(self, source, target, which):
        if self.modal or not source:
            return
        idx, before, after = source.pop()
        self.rf.set(idx, before if which == "undo" else after)
        self.rf.save()
        target.append((idx, before, after))
        self.rebuild(idx)
        where = [i for i, (f, _) in enumerate(self.items) if f == idx]
        if where:
            self.goto(where[0])

    # ---- keys and buttons ----
    def on_key(self, _s, key):
        if self.modal or not self.session_open:
            return
        shift = dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift)
        if key == dpg.mvKey_D:
            self.step(+1, not shift)
        elif key == dpg.mvKey_A:
            self.step(-1, not shift)
        elif key == dpg.mvKey_Spacebar:
            self.mark("confirm")
        elif key == dpg.mvKey_E:
            self.mark("empty")
        elif key == dpg.mvKey_Q:
            self.mark("vr")
        elif key == dpg.mvKey_Z:
            self.move_history(self.undo, self.redo, "undo")
        elif key == dpg.mvKey_X:
            self.move_history(self.redo, self.undo, "redo")

    def on_setting(self, *_):
        if self.session_open and self.cur is not None:
            self.rebuild(self.cur)
            if self.rf.get(self.cur) is None:
                self.load_frame()
            else:
                self.set_views()

    def export_vr(self):
        if self.rf is None:
            return
        out = rs.REVIEW_DIR / f"{self.key}.needs_vr.json"
        n = self.rf.export_needs_vr(out)
        self.status(f"wrote {n} frames that need VR to {out}")

    # ---- messages from the backend ----
    def poll(self):
        while True:
            try:
                msg = self.be.out.get_nowait()
            except queue.Empty:
                break
            if msg[0] == "status":
                self.status(msg[1])
            elif msg[0] == "opened":
                self.on_opened(msg[1])
            elif msg[0] == "frame" and self.session_open and msg[1] == self.cur:
                self.refresh()
            elif msg[0] == "scan":
                self.scan_done = (msg[1], msg[2])
                self.update_status()
                if self.session_open and len(self.be.scan.frames) - self.last_rebuild_scan >= 150:
                    self.rebuild(self.cur)
                    if self.cur is None and self.items:
                        self.goto(0)
            elif msg[0] == "error":
                self.status(msg[1], (255, 120, 120))

    def tick(self):
        self.poll()
        self.mouse_tick()

    # ---- window ----
    def pick(self, tag, attr):
        def cb(_s, app_data):
            self.modal = False
            sel = app_data.get("selections") or {}
            p = Path(next(iter(sel.values()))) if sel else Path(app_data["file_path_name"])
            if p.is_file():
                setattr(self, attr, str(p))
                dpg.set_value(tag, str(p))
                if attr == "weights":
                    self.defaults_from_weights(p)
        return cb

    def defaults_from_weights(self, p):
        try:
            import torch
            tr = torch.load(p, map_location="cpu", weights_only=False)["config"]["train"]
            src = (tr.get("sources") or [tr])[0]
            if not self.calib and src.get("calibration") and Path(str(src["calibration"])).is_file():
                self.calib = str(src["calibration"]); dpg.set_value("calib_txt", self.calib)
            if src.get("depth_mode"):
                self.mode = src["depth_mode"]; dpg.set_value("mode", self.mode)
        except Exception as e:                                  # only a convenience
            self.status(f"could not read defaults from {p.name}: {e}", (255, 170, 110))

    def build(self):
        with dpg.texture_registry():
            blank = lambda w, h: to_texture(np.full((h, w, 3), av.BG, np.uint8))
            dpg.add_dynamic_texture(PW, PH, blank(PW, PH), tag="tex_rgb")
            dpg.add_dynamic_texture(PW, PH, blank(PW, PH), tag="tex_td")
            dpg.add_dynamic_texture(STRIP_W, STRIP_H, blank(STRIP_W, STRIP_H), tag="tex_strip")
        for tag, attr, start, exts in (("dlg_svo", "svo", DATA_DIR, (".svo2", ".svo")), ("dlg_weights", "weights", OUTPUTS_DIR / "fishnet", (".pt",)),
                                       ("dlg_calib", "calib", OUTPUTS_DIR / "calibration", (".yml", ".yaml"))):
            with dpg.file_dialog(show=False, modal=True, tag=tag, width=720, height=460, callback=self.pick({"dlg_svo": "svo_txt", "dlg_weights": "weights_txt", "dlg_calib": "calib_txt"}[tag], attr),
                                 cancel_callback=lambda *_: setattr(self, "modal", False), default_path=str(start if start.exists() else Path.home())):
                for e in exts:
                    dpg.add_file_extension(e, color=(0, 255, 0))
        open_dlg = lambda tag: (setattr(self, "modal", True), dpg.show_item(tag))
        with dpg.window(tag="main"):
            with dpg.group(horizontal=True):
                dpg.add_button(label="Recording...", callback=lambda: open_dlg("dlg_svo"))
                dpg.add_button(label="Weights...", callback=lambda: open_dlg("dlg_weights"))
                dpg.add_button(label="Calibration...", callback=lambda: open_dlg("dlg_calib"))
                dpg.add_combo(DEPTH_MODES, default_value=self.mode, width=130, tag="mode", callback=lambda _s, v: setattr(self, "mode", v))
                dpg.add_checkbox(label="import my VR labels", default_value=True, tag="import_vr")
                dpg.add_button(label="Start session", callback=self.start_session)
                dpg.add_button(label="Export needs-VR list", callback=self.export_vr)
            dpg.add_text(self.svo or "recording: none", tag="svo_txt", color=(150, 200, 255))
            dpg.add_text(self.weights or "weights: none", tag="weights_txt", color=(150, 200, 255))
            dpg.add_text(self.calib or "calibration: factory (or the one the weights were trained with)", tag="calib_txt", color=(150, 200, 255))
            dpg.add_text("", tag="status", color=FRAME_STATUS, wrap=STRIP_W)
            with dpg.group(horizontal=True):
                for tag, layer, tex in (("dl_rgb", "l_rgb", "tex_rgb"), ("dl_td", "l_td", "tex_td")):
                    with dpg.drawlist(PW, PH, tag=tag):
                        dpg.draw_image(tex, (0, 0), (PW, PH))
                        dpg.add_draw_layer(tag=layer)
            with dpg.drawlist(STRIP_W, STRIP_H, tag="dl_strip"):
                dpg.draw_image("tex_strip", (0, 0), (STRIP_W, STRIP_H))
            with dpg.group(horizontal=True):
                dpg.add_checkbox(label="zoom to the fish", default_value=True, tag="zoom", callback=self.on_setting)
                dpg.add_checkbox(label="top-down drag: depth only", default_value=False, tag="depth_only")
                dpg.add_slider_int(label="cloud height band (mm)", tag="band", default_value=150, min_value=30, max_value=600, width=120, callback=self.on_setting)
                dpg.add_slider_float(label="show fish above", tag="thr", default_value=0.3, min_value=0.1, max_value=0.95, width=110, callback=self.on_setting)
            with dpg.group(horizontal=True):
                dpg.add_slider_int(label="merge skeletons closer than (mm)", tag="dedup", default_value=100, min_value=10, max_value=300, width=110, callback=self.on_setting)
                dpg.add_slider_int(label="frames between listed fish frames", tag="spacing", default_value=30, min_value=5, max_value=150, width=110, callback=self.on_setting)
                dpg.add_slider_int(label="frames between probes", tag="probe", default_value=30, min_value=10, max_value=600, width=110, callback=self.on_setting)
            dpg.add_text("", tag="fish_txt")
            dpg.add_text("A / D: previous / next unreviewed   Shift+A / D: previous / next in the list   Space: confirm   E: empty   Q: send to VR   Z / X: undo / redo   "
                         "wheel: zoom   drag a point to move it", color=(150, 150, 150))
        with dpg.handler_registry():
            dpg.add_key_press_handler(callback=self.on_key)
            dpg.add_mouse_wheel_handler(callback=self.on_wheel)
            dpg.add_mouse_click_handler(button=0, callback=lambda *_: self.on_strip_click())

    def close(self):
        if self.rf is not None:
            self.rf.save()
        self.be.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--svo", help="recording")
    p.add_argument("--weights", help="checkpoint written by the training notebook (default: outputs/fishnet/fishnet_main_1f.pt if it exists)")
    p.add_argument("--calibration", help="OpenCV calibration YAML (default: the one the weights were trained with)")
    p.add_argument("--depth-mode", help="sl.DEPTH_MODE name (default: the weights', else NEURAL_PLUS)")
    p.add_argument("--start", action="store_true", help="start the session straight away")
    p.add_argument("--review-dir", help=argparse.SUPPRESS)                      # test hook: keep the working files somewhere else
    p.add_argument("--screenshot", help=argparse.SUPPRESS)                      # test hook: save the window once a frame is shown, then exit
    a = p.parse_args()
    if a.review_dir:
        rs.REVIEW_DIR = Path(a.review_dir)
    default_w = OUTPUTS_DIR / "fishnet" / "fishnet_main_1f.pt"
    if a.weights is None and default_w.is_file():
        a.weights = str(default_w)

    dpg.create_context()
    app = App(a)
    app.build()
    dpg.create_viewport(title="Fish annotator", width=STRIP_W + 40, height=PH + 330)
    dpg.setup_dearpygui()
    dpg.set_primary_window("main", True)
    dpg.show_viewport()
    if a.weights and not (a.calibration and a.depth_mode):
        app.defaults_from_weights(Path(a.weights))
    if a.calibration:
        app.calib = a.calibration; dpg.set_value("calib_txt", a.calibration)
    if a.depth_mode:
        app.mode = a.depth_mode; dpg.set_value("mode", a.depth_mode)
    if a.start:
        app.start_session()
    shot_at = None
    try:
        while dpg.is_dearpygui_running():
            app.tick()
            dpg.render_dearpygui_frame()
            if a.screenshot:
                if shot_at is None and app.frames_drawn and app.be.scan is not None and app.scan_done[0] > 30:
                    shot_at = dpg.get_frame_count() + 8
                elif shot_at is not None and dpg.get_frame_count() == shot_at:
                    dpg.output_frame_buffer(a.screenshot)
                elif shot_at is not None and dpg.get_frame_count() > shot_at + 12:
                    break
    finally:
        app.close()
        dpg.destroy_context()


if __name__ == "__main__":
    sys.exit(main())
