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

`pyzed` is not on PyPI. The ZED SDK ships a helper that downloads the matching wheel; run it with
this project's interpreter so it installs into `.venv` (adjust the path to your SDK install):

```powershell
uv run python "C:\Program Files (x86)\ZED SDK\get_python_api.py"
```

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

Files are named `<recording>_<frame>_left.png` / `_right.png`; existing files are never overwritten.

## Stubs (not implemented yet)

`scripts/calibrate_stereo.py`, `scripts/atlantic_salmon_cv/calibration.py`, `scripts/inspect_dataset.py`, `scripts/undistort_frames.py`.
