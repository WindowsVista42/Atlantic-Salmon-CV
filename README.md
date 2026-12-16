# Atlantic Salmon Computer Vision

UMBC CMSC 672 Computer Vision project: non-invasive Atlantic salmon measurement in recirculating
aquaculture systems (RAS) using a ZED Mini stereo camera. See `docs/` for the project proposal and
the ZED Mini calibration capture procedure.

## Setup (Windows 10/11)

Prerequisites: [uv](https://docs.astral.sh/uv/), NVIDIA driver + CUDA, [ZED SDK](https://www.stereolabs.com/developers/release), ffmpeg.

```powershell
uv sync
```

### Installing pyzed

`pyzed` is not on PyPI. This wraps the helper that ships with the ZED SDK (it downloads the matching wheel and
installs it into `.venv`; `requests` and `pip` are dev dependencies because the helper needs them) and then runs the
environment check. Set `ZED_SDK_ROOT_DIR` if the SDK isn't in `C:\Program Files (x86)\ZED SDK`:

```powershell
uv run python scripts/install_pyzed.py
```

A plain `uv sync` uninstalls `pyzed` (it isn't in the lockfile), so rerun the script afterwards. `uv run` does not.

Verify the install:

```powershell
uv run python scripts/check_env.py
```

## Data

Data lives in Box and is copied manually into `data/` (gitignored). See [`data/README.md`](data/README.md).

## Frame picker

A minimal player for picking frames out of a ZED recording. Saves left and right images at full resolution.

```powershell
uv run python scripts/frame_picker.py data/zed_calibration/<recording>.svo2
```

Run without an argument and use the Open button to browse. The first save asks for an output folder, which is then used for the rest of the session.

| Input | Action |
|---|---|
| Slider | Scrub |
| Left / Right | Step 1 frame (Shift: ~1 s) |
| Mouse wheel | Step 5 frames |
| Space | Play / pause |
| S | Save current frame |

Each save writes four PNGs: `<recording>_<frame>_left.png` / `_right.png` (rectified, as the SDK uses for depth) and
`<recording>_<frame>_unrect_left.png` / `_unrect_right.png` (raw, use these for calibration). Existing files are never overwritten.

## Finding calibration frames

Scan a recording for frames where the board is fully visible in both eyes, then review candidates y/n:

```powershell
uv run python scripts/scan_board.py "data/.../recording.svo2"          # once; writes outputs/board_scan/<name>.json
uv run python scripts/review_candidates.py "data/.../recording.svo2"   # Y = save rectified + unrectified pair, N = skip, B = undo
```

The first accept asks for an output folder. Candidates are ordered so the next one differs most from what you already accepted.

### Depth as a point cloud

Scrub a recording like in the frame picker and see the SDK's depth (NEURAL by default) as a colour point cloud. Tick **Live 3D** (or press
L) and a 3D window opens and follows the scrub or playback (Space): depth is computed in a background thread, the newest frame wins if
you move faster than depth can run, and the 3D window keeps the view you rotated to. D makes a one-off cloud for the current frame,
saved as `outputs/pointclouds/<recording>_<frame>.ply` and opened in its own window.

The window starts on the factory calibration. **Load calibration...** opens an OpenCV calibration YAML (see below for the format), **Use factory** goes back;
switching keeps your frame, and the line under the buttons shows what the SDK reports (focal length, baseline, lens model). If the SDK refuses a file it
says so and keeps the previous calibration.

```powershell
uv run python scripts/pointcloud_viewer.py "data/.../recording.svo2" [--depth-mode NEURAL] [--calibration file.yml]
uv run python scripts/view_pointcloud.py outputs/pointclouds/<name>.ply        # reopen a saved cloud
```

### WebXR point cloud viewer (Quest or desktop browser)

A server on this PC reads a recording, computes depth with the SDK, and sends point clouds to a three.js page that shows
a random frame at 1:1 scale on a black background and swaps it every few seconds. The data stays on the PC.

```powershell
uv run python scripts/xr_server_gui.py [recording.svo2] [--calibration file.yml]
```

Choose the recording, calibration, depth mode, frame range and point filter in the window, then **Start server**. Changing a
setting while it runs updates the pages. It lists the URLs: on the Quest open the `https://<PC address>:8443/` one and accept
the one-time certificate warning (a self-signed certificate for the PC's LAN addresses is made with the `openssl` that ships
with Git, in `outputs/xr_server/`; WebXR needs HTTPS on any device other than the PC itself); on the PC
`http://localhost:8000/` also works, with mouse orbit when no headset is connected. In a headset: ENTER VR, any trigger = next
random frame. Allow Python through the Windows firewall on private networks when asked.
The page loads three.js 0.160.0 from the jsDelivr CDN, so the viewing device needs internet access.

#### Annotating fish skeletons in VR

Hold the **left grip for 1 s** to start a session (again to end it). A session is a named folder
`outputs/annotations/<name>/labels.json` (the name is generated; the server window can resume an old one, as long as the
recording, calibration and depth mode are unchanged, since the 3D points depend on them). Each fish is six keypoints placed
head to tail, inside the fish: snout tip, head / gill cover, front body, rear body, caudal peduncle, tail fork
([docs/fish-keypoints.md](docs/fish-keypoints.md)). The server uses the primary underwater calibration in `configs/`
unless you pick another (`--factory` for the factory one); it is for 720p recordings from camera SN15044540. Points are saved as millimetres in the ZED left-camera frame, with the
frame's intrinsics K, after every change; frames you looked at and found empty are stored as such (negative examples).

| | |
|---|---|
| right trigger | place the next keypoint at the yellow cursor (12 cm in front of the controller) |
| right grip | undo the last keypoint |
| right pad / stick click | this keypoint is not visible |
| left pad / stick | right/left = frame +1/-1; up/down = jump ahead/back (1 s by default); hold any direction to scrub |
| left trigger | random frame |
| left grip | tap = mark the frame empty; hold 1 s = start/end session |
| both grips | hold 0.6 s = recentre: the cloud goes back in front of you |

`?hand=left` swaps the hands, `?reach=0.15` moves the cursor. Vive trackpads must be clicked, not just touched. Text in front
of you confirms each action and shows the live length (cm) of each fish through a spline of its points. The jump time and the
frames prefetched either side (k) are set in the server window; the frame after and the jump target are rendered first. Frames
you move past are not stored unless a fish is complete. Desktop keys, for checking the flow without a headset: arrows, J, S, E, U.

### Training the skeleton model

`notebooks/fishnet_poc.ipynb` trains the 6-keypoint model on every annotated recording (found automatically under
`outputs/annotations/`) and compares a single-frame model (`1f`) with one that also sees the two previous frames (`3f`),
with photometric, depth-noise and particle augmentations. It is resumable and can run unattended; details in
[docs/fishnet-training.md](docs/fishnet-training.md). `FISHNET_SMOKE=1` does a dry run on a handful of frames.

```powershell
uv run jupyter-execute notebooks/fishnet_poc.ipynb --inplace
```

### Fixing up predictions and confirming VR labels

`scripts/fish_annotator.py` goes through a recording frame by frame (your VR labels, frames where the model sees a fish, and
frames to check for missed fish), shows the frame next to a top-down point cloud, and lets you drag the keypoints, confirm,
mark empty or send a frame back to VR. It saves the labels training reads; see [docs/fish-annotator.md](docs/fish-annotator.md).

```powershell
uv run --group train python scripts/fish_annotator.py --svo "data/.../recording.svo2" --start
```

### Automatic selection

`scripts/auto_select_frames.py` picks frames from the scan automatically so the board covers as much of the image as
possible without oversampling any one spot, and shows the result in a window: parameters (change and press Run),
a coverage map, a scrollable list of the picked frames (tick/untick, click to preview) and an export button.

```powershell
uv run python scripts/auto_select_frames.py "data/.../recording.svo2"
uv run python scripts/auto_select_frames.py "data/.../recording.svo2" --headless --export-dir data/auto_calib   # no window
```

## Stubs (not implemented yet)

`scripts/calibrate_stereo.py`, `scripts/atlantic_salmon_cv/calibration.py`, `scripts/inspect_dataset.py`, `scripts/undistort_frames.py`.
