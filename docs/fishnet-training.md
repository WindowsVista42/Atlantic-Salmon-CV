# FishNet training

`notebooks/fishnet_poc.ipynb` trains two models on every annotated recording and compares them:

- `1f` takes the current frame.
- `3f` takes the current frame and the two before it.

Both predict the 6 keypoints as 3D points (mm, rectified left camera frame).

The code is in `scripts/atlantic_salmon_cv/` and the notebook drives it: `fishnet_data.py` (sources, cache, split, dataset),
`fishnet_aug.py` (augmentations, see `fishnet-augmentations.md`), `fish_model.py` (network, decode), `fishnet_train.py` (loss,
training loop, metrics). It's in modules because DataLoader workers on Windows can't load classes defined in a notebook.
Tests are in `tests/test_fishnet.py` and run on CPU with synthetic data.

## Running

Run all cells, or `uv run jupyter-execute notebooks/fishnet_poc.ipynb --inplace`.

- The first code cell sets `FISHNET_SMOKE`. `"1"` is a dry run: a handful of frames per recording, 4 training steps, run name
  `smoke`. It's the only thing that exercises the real SVO decode, which needs the ZED SDK and the GPU. `"0"` is the full run
  (run name `main`). Restart the kernel after changing it.
- Training is step-based and resumable. `last.pt` is written every 500 steps to `outputs/fishnet/runs/<run>_<variant>/`. If
  the run stops, run the notebook again and each variant carries on. A finished variant just re-saves its weights.
- Final weights: `outputs/fishnet/fishnet_main_1f.pt` and `fishnet_main_3f.pt`. `best.pt` in each run folder is the
  checkpoint with the lowest validation loss.
- Settings are at the top of the first code cell: `STEPS`, `BATCH`, `VARIANTS`, `VAL_RECORDINGS`, `AUG`, `INCLUDE`/`EXCLUDE`.
- Default is 20,000 steps of batch 16. With around 1,000 training samples that's roughly 320 epochs. For about 300 epochs,
  set `STEPS = 300 * samples / 16`.

## Data

Every `outputs/annotations/*/labels.json` with the current 6-keypoint list is picked up. Sessions with the same recording,
calibration and depth mode are merged into one source, and when two sessions labeled the same frame the later edit wins.
Frames marked empty are kept as negatives. A fish with a missing keypoint is dropped, and so is a frame that only had such
fish.

Frames are decoded once from the SVO into `data/fishnet_cache_v2/<source>/<frame>.npz` at 640x360 (RGB as PNG, depth as 16-bit
mm PNG, about 0.4 MB a frame). Only missing frames are decoded, so reruns are fast. Both models share the cache. Frames the
SDK reports as corrupted get a `.bad` marker and are skipped, and the clip repeats the next newer frame instead.

The held-out set is whole blocks of 300 consecutive frames per recording, about 20% of the samples. Random frames would leak,
since neighbouring frames show the same fish. Set `VAL_RECORDINGS = ("<svo stem>",)` to hold out an entire recording. That's a
harder test, but the same fish may still appear in other recordings.

## Model

ConvNeXt-tiny encoder (ImageNet pretrained), an FPN down to stride 4, and three heads: a fish-centre heatmap, pixel offsets
from the centre to each keypoint, and log depth per keypoint. Decoding takes heatmap peaks above 0.3, reads the offsets and
depth there, and back-projects with the camera matrix K.

Each frame is 5 channels: RGB, depth in metres, and a depth-valid mask. `3f` stacks three frames, newest first, giving 15
channels. The stem conv starts as the pretrained RGB weights on the newest frame and zeros everywhere else, so a fresh `3f`
model gives the same output as a fresh `1f` model and learns to use depth and history during training. The notebook checks this.

## Training

Loss is the sum of four terms with equal weight: focal loss on the heatmap, and L1 on the offsets, on log depth and on the
back-projected 3D points. The last three are applied on a small disc around each fish centre, because decoding reads them at
the predicted peak, which can sit a few cells off the true centre.

AdamW, learning rate 1e-4 for the encoder and 4e-4 for the rest, 300 warmup steps, cosine decay, bf16, gradient clip 10.
Both variants use the same split, augmentation, seed and schedule. Validation runs every 1,000 steps on the clean held-out
set and on the held-out set under a fixed-seed augmentation.

## Evaluation

A prediction counts as a detection of a fish when its mean keypoint distance is under 100 mm. Reported: recall, false
positives (including on empty frames), 3D error per keypoint, 2D error in pixels, and fork-length error (snout to tail fork).
Error is only measured on detected fish, so read it next to recall.

The notebook also measures temporal stability on held-out fish. It runs a 90-frame clip through both models, follows the fish,
and reports z jerk (mean |z[t+1] - 2 z[t] + z[t-1]| over keypoints, which is mostly depth flicker) and the variation of fork
length along the clip. Lower is steadier. This is what shows whether `3f` helps, since the accuracy numbers alone won't.

## Masked loss (separate run)

`notebooks/fishnet_masked.ipynb` trains a `1f` model where the heatmap's "no fish here" loss only counts around the annotated fish
in a frame, and everywhere in frames marked empty. The idea is that fish you didn't annotate in a labelled frame stop being
pushed down. The mask (`atlantic_salmon_cv/fishnet_mask.py`) is a capsule along the six keypoints, as wide as the body (half-width
as a fraction of fork length: 0.10 gill cover, 0.12 front body, 0.10 rear body, 0.055 peduncle, measured from the depth map), scaled
by distance, then trimmed to cells whose depth is within 150 mm of the fish. It is built from the augmented keypoints. Only the
training set is masked; the validation loss is unchanged. It is off unless `data["loss_mask"]` is set, so `fishnet_poc.ipynb`
trains exactly as before. `scripts/mask_tests.py` has the width measurement and the shape comparison.

The notebook compares the result with `fishnet_main_1f.pt` on held-out frames the baseline didn't train on: the usual table, recall
and unmatched detections against threshold, and a gallery of detections that match no label. Those unmatched detections aren't
errors by definition, so the gallery is for judging by eye.

## What isn't verified

The real SVO decode and cache build, GPU speed, and the accuracy on real data haven't been run. What was run: the unit tests,
the notebook end to end on CPU against synthetic frames, and the augmentations on real frames from an older recording. See the
2026-12-05 entry in `zed-calibration-notes.md`.
