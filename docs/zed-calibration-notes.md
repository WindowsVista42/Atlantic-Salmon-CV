# ZED calibration lab log

Append-only. One entry per attempt (worked or not): date, what, why, result, decision. Evidence lives in
`notebooks/underwater_acrylic_calibration.ipynb`; this is the short durable summary.

Scope: underwater, camera in the acrylic box (`water acrylic box.svo2` near, `water far acrylyc box.svo2` far).

## SDK behavior claims

Status is **unverified** until an experiment here confirms it. Sources: `sl.pyi` = `.venv/Lib/site-packages/pyzed/sl.pyi`.

| # | Claim | Source | Status |
|---|---|---|---|
| C1 | `VIEW.LEFT/RIGHT` are rectified; `VIEW.*_UNRECTIFIED` are raw. | sl.pyi `VIEW` enum | partly verified: the two views visibly differ (E3 figure); not yet checked that rectified is geometrically straighter |
| C2 | Self-calibration (`camera_disable_self_calib=False`) changes rectification parameters but not the unrectified images. | inferred from sl.pyi:9524 | **verified on the 720p far file** (1 frame): unrectified identical, rectified differs (fx 733.19 off vs 733.34 on). On the 1080p near file no difference at all, so the effect varies by file |
| C3 | `optional_opencv_calibration_file` replaces the factory calibration, and works on SVO playback. | sl.pyi:9594 (SVO not mentioned); Stereolabs forum "SVO Calibration at posteriori" says yes | unverified (Stage 4) |
| C4 | `R` in the OpenCV YAML is a 3x3 matrix (Stereolabs tutorial) or a 3x1 Rodrigues vector (docs table). | conflicting docs | unverified (Stage 4a) |
| C5 | `T` in the YAML is in mm with `T[0]` about -baseline. | Stereolabs docs page | unverified (Stage 4a) |
| C6 | ZED `disto` order `[k1,k2,p1,p2,k3,k4,k5,k6,s1..s4]` matches OpenCV. | sl.pyi:6831 | unverified (Stage 4a) |
| C7 | The factory conf `k1..k4` are RAD_TAN or FISHEYE (unknown). | `SN15044540.conf` | **verified (E1): FISHEYE**; SDK `disto` = `[k1,k2,0,0,k3,k4,0,0,...]` |
| C8 | Frame size/rate of all calibration SVOs is 1080p15. | user | **false for the far recording** (E5): 1280x720 @ 30 fps |
| C9 | SDK `stereo_transform` T sign matches the YAML `T`. | docs say YAML `T[0]` negative | SDK raw `T_mm[0]` = **+63.12**; YAML sign unverified (Stage 4a) |

## Log

### 2026-11-10: environment
- pyzed: `import pyzed.sl` failed with "DLL load failed" although the SDK `bin` is on PATH. Python 3.8+ does not search PATH for a `.pyd`'s dependencies on Windows. Fixed with `os.add_dll_directory` in `zed_io._import_sl`. **Verified**: `check_env.py` passes.
- `get_python_api.py` failed under uv (needs `requests`, calls `pip`, which uv venvs lack). Added `requests`, `pip` as dev deps and wrapped it in `scripts/install_pyzed.py`. **Verified**: installs and imports.
- `uv sync` uninstalls pyzed (not in the lockfile). **Verified** with `uv sync --dry-run`. Rerun `install_pyzed.py` after a sync.
- Found that the frame picker (`VIEW.LEFT/RIGHT`) saved rectified frames only, which are wrong for calibration (the factory model has already been applied). Now saves rectified and `_unrect` pairs.

### 2026-11-10: Stage 0 (notebook section "Stage 0")
Tried: E1-E5 on `water acrylic box.svo2` (near) and `water far acrylyc box.svo2` (far), frame 917 of the near file for E2/E3.
- E5 **recordings**: near is 1920x1080 @ 15 fps, 1835 frames. **Far is 1280x720 @ 30 fps, 6955 frames**, not 1080p15 as assumed. Factory conf numbers suggest HD (720p) has a different field of view than FHD (HD `fx`=773.3 -> HFOV about 80 deg; FHD `fx`=1546.7 -> about 65 deg; inference from the conf, not measured), so 720p pixels are not a simple rescale of 1080p ones. Decision: calibrate per resolution; start with the near (1080p) file; do not merge the far file into it without a check.
- E1 **model**: raw distortion model is **FISHEYE** with 4 coefficients (k1,k2,k3,k4 in the OpenCV fisheye sense, assuming that equivalence). Decision: use `cv2.fisheye.calibrate`/`stereoCalibrate`, not the stub's 5-parameter polynomial. The earlier plan's "constrained polynomial flags" (`FIX_K3`, `ZERO_TANGENT_DIST`) become `cv2.fisheye` flags (`CALIB_FIX_SKEW`, `CALIB_RECOMPUTE_EXTRINSIC`, `CALIB_FIX_K3/K4` etc.), to be chosen in Stage 3. YAML `D` shape for fisheye (4 vs 14 coefficients) is open: Stage 4a.
- E4 **readback**: SDK raw `fx, fy, cx, cy` and distortion equal the conf's `[LEFT_CAM_FHD]`/`[RIGHT_CAM_FHD]` exactly. Baseline 63.127 mm (conf 63.1218). Units are pixels and mm (we set `coordinate_units=MILLIMETER`). Raw `T_mm` = `[+63.12, -0.011, -0.839]`: positive x, opposite to the sign Stereolabs' docs give for the YAML.
- E2/E2b **self-cal**: unrectified and rectified pixels and all readback parameters identical with self-cal on vs off, with depth `NONE` and `PERFORMANCE`. No observable effect on this SVO. We still disable it for repeatability and when loading a custom calibration.
- E3 **rectified vs unrectified**: visibly different framing (see `outputs/review/stage0_rect_vs_unrect.png`). The sampled frame has the board cut off at the right edge, so it says nothing about straightness yet.

### 2026-11-10: resolution survey of all recordings
- Checked every SVO in `data/Calibrations and Video 10_30_2026/`. All open-air and glass recordings are 1920x1080 @ 15 fps. In the acrylic session the far calibration (`water far acrylyc box`) and both fish videos (`water acrylic fish shallow`, `water acrylic fish view deep`) are **1280x720 @ 30 fps**; only `water acrylic box` (near) is 1080p.
- Consequence: a calibration only applies to its own image size (the factory conf has separate FHD/HD sections with different `fx` and, by inference, different FOV). Stereolabs docs say the SDK adapts a YAML to other resolutions at runtime; unverified here and suspect given the FOV difference, so we do not rely on it.
- Decision (user OK): calibrate **only the 720p far file** for now, since it matches the acrylic fish videos. The 1080p near file is out of scope. Never mix resolutions in one fit.
- The far file has a corrupted frame at 4566 (`CORRUPTED_FRAME`); the picker now skips it.

### 2026-11-10: Stage 0 redone on the 720p far file (notebook now uses it)
Why: scope is the 720p far file only, and E2 on the 1080p file turned out not to represent it.
- E1/E4 at 720p: model FISHEYE; SDK raw `fx, fy, cx, cy` and distortion equal the conf's `[LEFT_CAM_HD]`/`[RIGHT_CAM_HD]` (fx 773.335, cx 653.055, cy 354.457 left); baseline 63.127 mm; `T_mm` = [+63.12, -0.011, -0.839]. Rectified (PINHOLE) left fx 733.19, cx 638.2, cy 357.0.
- **E2 corrected**: on the 720p file self-cal **does** change the rectified output (fx 733.1938 off vs 733.3446 on; visible edge differences between rectified images, max diff about 3 gray levels, amplified x50 in the figure) while unrectified images stay pixel-identical (checked with depth NONE and PERFORMANCE). My earlier statement that self-cal had "no observable effect" was only true for the 1080p near file. Decision: keep `disable_self_calib=True` so rectified output / depth are repeatable; unrectified export is unaffected either way.
- The auto-picked display frame (600, first full board found by sampling) is **in air**: the recording starts with someone holding the board in the lab before the box goes underwater. Calibration frames must come from the underwater part of this recording.
- Figures: `outputs/review/stage0_E2_selfcal_off_vs_on.png`, `outputs/review/stage0_E3_rect_vs_unrect.png`.

### 2026-11-10: Stage 2, corner detection on user-extracted frames (notebook "Stage 2")
Input: `data/acrylic_calib/` holds 22 pairs (rectified + `_unrect`): 16 from `water far acrylyc box` (720p, used) and 6 from `water acrylic box` (1080p, excluded). Method: `findChessboardCornersSB` (exhaustive + accuracy), 11x8 then 8x11.
- **Detection**: all 16 far pairs find the full board in both eyes, as **11x8** inner corners (so the 12x9-square board reading was right).
- **Doubled board**: every frame shows two boards stacked vertically (hands between them); the upper one is rippled/blurred, consistent with the water-surface reflection the user described. The detector locked onto the lower, sharp one in all 32 images (judged by eye from the overlays; user to confirm that this is the real board). No frame needed reflection mitigation.
- **Coverage problem (main finding)**: the board is small, about 180x140 px of 1280x720 per frame, and all 16 frames sit near the image center: corners span only roughly x 390-870 and y 330-490 in the left eye. Nothing near the edges or corners, and all frames have a similar frontal orientation/scale. A 4-coefficient fisheye fit would be constrained only near the center and extrapolate at the edges, where distortion is largest. The capture doc's 9 far positions across the frame are not represented in these 16 frames.
- Gate A (user): pending; no frames dropped or added yet.

### 2026-11-10: whole-recording board scan (`scripts/scan_board.py`, `scripts/review_candidates.py`)
Tried: detect the board (11x8, unrectified, `findChessboardCornersSB`) every 10th frame of `water far acrylyc box.svo2` (712 samples, plus the 16 already-extracted frames), to see what board poses the recording actually contains.
- Board found in the left eye in 577 samples, in both eyes in 573. 4566 is the only known corrupted frame (not sampled).
- The recording goes underwater around frames 1100-1300 and is back in air from about 6800. Blue/green ratio of the image separates them (underwater about 0.1-0.15, air 0.7-1.0), so the scan stores that "tint" and the review UI offers only frames below 0.3 by default (heuristic specific to this tank/lighting). Underwater frames with the board in both eyes: 551, frames 1300-6690. 22 more board frames are in air.
- **Pose variety is very small**, in the underwater part: board width 168-178 px (5th-95th percentile, so one distance), centre x 481-767 and y 389-416 (a narrow band near the image centre), and tilt small: only 90 of 551 frames have |tilt_x| > 0.03 and 37 have |tilt_y| > 0.03 (a 0.03 length ratio is very roughly 10 degrees at this distance; my estimate, not measured). The capture doc's 9 far positions and 20-40 degree tilts are not in this recording. The 16 frames the user extracted are representative of it, so more frames add little new information.
- Why it matters (not tested yet): a planar target at one distance with little tilt makes focal length and board distance hard to separate in `calibrate`, so fx/cx/cy and the distortion beyond the centre may come out poorly determined. The trial calibration (Stage 3) should report parameter uncertainty and not be trusted blindly.
- Tooling: the review UI orders candidates by difference from accepted frames (position, size, tilt), skips near-duplicates (within 15 frames) and blurry frames, exports rectified + `_unrect` PNGs like the picker, and counts frames already in the export folder as accepted. Logic smoke-tested headless; the window itself not yet driven.
