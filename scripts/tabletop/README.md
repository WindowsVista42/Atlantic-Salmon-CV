# Salmon length and weight from a photo

A two-stage pipeline for Atlantic salmon lying on a table, photographed with a ZED Mini (RGB, plus a RAFT depth map for the scale).

- **Stage 1 (network).** A U-Net with a ResNet34 encoder, RGB input only, predicts the fish mask and the snout and fork keypoints.
- **Scale (cm per pixel).** Median depth under the *predicted* mask, divided by the factory focal length `fx` from the camera `.conf`.
- **Length.** Snout-fork pixel distance x scale, then a linear calibration to hand-measured length.
- **Stage 2 (weight).** Ridge regression on log features, standardized, penalty chosen by RidgeCV (leave-one-out), with Duan's smearing factor on the back-transform.
- **Models.** M, M2, M3 differ only in the Stage 2 features:

| Model | Features (all in cm / cm^2) |
|---|---|
| **M** | length, area |
| **M2** | length, area, max height |
| **M3** | length, area, max height, dorsal height |

The code uses these same names everywhere (the `SETS` dictionaries, CSV columns such as `weight_M3_mape_pct`, and printed tables). The two height features are named `max_width_cm` and `dorsal_width_cm` in the code and CSVs. They are the back-to-belly **height** of the side-view mask (the fish's thickness is the unseen dimension). `weight_model.py` also keeps a few older comparison variants (`A_length`, `B3_body+dorsal`, `C_rgbd`, `D_LxWxT`) for its own diagnostic report; they are not part of M, M2 or M3.

## 0. Install

```
pip install torch torchvision segmentation-models-pytorch albumentations opencv-python-headless \
            scikit-learn pandas scipy joblib pillow matplotlib
```

The first Stage 1 training downloads ImageNet weights (needs internet). A GPU or Apple MPS is used if present.

## 1. Data splits (made once by `prepare_manifest.py`)

- 359 fish: 253 RGB photos, 106 RGB-D fish (54 Oct, 52 Dec).
- **Test split** (about 20% of fish, grouped by fish, stratified by dataset and weight quartile): 73 fish (53 RGB, 20 RGB-D). Used only by `final_test.py`.
- **Development set**: 286 fish (200 RGB, 86 RGB-D: 44 Oct, 42 Dec), in 5 folds of about 57. Only dev fish are used for training.

| Test | Stage 1 and Stage 2 train on | Scored on (network predictions only) |
|---|---|---|
| **Test 1** (Oct to Dec) | 200 RGB + 44 Oct dev RGB-D | 42 Dec dev RGB-D (with `--score_dev_only`) |
| **Test 2** (Dec to Oct) | 200 RGB + 42 Dec dev RGB-D | 44 Oct dev RGB-D |
| **Test 3** (mixed, 5 folds) | per fold, the other 4 folds (about 160 RGB + 69 RGB-D) | that fold's RGB-D fish (86 in total) |
| **Final test** | all 286 dev fish (200 RGB + 86 RGB-D) | the 20 RGB-D test-split fish, once |

Training uses hand-labelled masks, keypoints and hand lengths. Every held-out fish is predicted from the network's output only (predicted mask and keypoints; scale from depth under the predicted mask). RGB photos have no depth, so they are used for training only.

## 2. Run order

```
# 1. Convert the two project CSVs into one manifest, then validate and split
python convert_manifests.py --root DATA --rgb_csv final_rgb.csv --rgb_img_dir <dir> --rgb_mask_dir <dir> \
       --rgbd_csv final_rgbd.csv --rgbd_dir <dir> --out DATA/manifest.csv
python prepare_manifest.py --manifest DATA/manifest.csv --root DATA --out manifest_prepared.csv
#    (optional) python repair_depth.py --manifest manifest.csv --root DATA --out_dir repaired_depth   # fills holes in depth maps

# 2. Hand-label features for Stage 2 training (writes results_final/features_gt_v2_belt_mode.csv)
python weight_model.py --manifest manifest_prepared.csv --root ./ --out results_final

# 3. Stage 1 networks (RGB only). 1 all-dev + 2 hold-out sessions + 5 folds. Checkpoints used everywhere: last.pt
python train.py --manifest manifest_prepared.csv --root ./ --out runs/rgb_final --fold -1 --epochs 120
python train.py --manifest manifest_prepared.csv --root ./ --out runs/rgb_hold_2026-12-04_rgbd --fold -1 --epochs 120 --exclude_sessions 2026-12-04_rgbd
python train.py --manifest manifest_prepared.csv --root ./ --out runs/rgb_hold_2026-10-23_rgbd --fold -1 --epochs 120 --exclude_sessions 2026-10-23_rgbd
for k in 0 1 2 3 4; do python train.py --manifest manifest_prepared.csv --root ./ --out runs/rgb_f$k --fold $k; done

# 4. Tests 1, 2, 3 end to end (predictions only) and the chart
python end_to_end_scenarios.py --manifest manifest_prepared.csv --root ./ \
       --features results_final/features_gt_v2_belt_mode.csv --conf ~/Downloads/SN15044540.conf \
       --hold_ckpt "runs/rgb_hold_{session}/last.pt" --fold_ckpt "runs/rgb_f{fold}/last.pt" \
       --score_dev_only --out results_final_dev
python plot_end_to_end.py --csv results_final_dev/end_to_end_scenarios.csv --out results_final_dev/end_to_end_mape.png

# 5. Final hold-out test: run ONCE, when nothing else will change
python final_test.py --manifest manifest_prepared.csv --root ./ --features results_final/features_gt_v2_belt_mode.csv \
       --conf ~/Downloads/SN15044540.conf --ckpt runs/rgb_final/last.pt --out results_final_test --confirm
python plot_end_to_end.py --csv results_final_dev/end_to_end_scenarios.csv --final_csv results_final_test/final_test_summary.csv \
       --out results_final_dev/end_to_end_mape_with_final.png

# 6. Pictures and diagnostics (optional)
python show_overlay.py --ckpt runs/rgb_final/last.pt --manifest manifest_prepared.csv --root ./ --conf ~/Downloads/SN15044540.conf --ids rgbd_003 --out show_overlay/
python show_prediction.py --ckpt runs/rgb_final/last.pt --manifest manifest_prepared.csv --root ./ --n 6 --out show/
python print_smear.py --manifest manifest_prepared.csv --features results_final/features_gt_v2_belt_mode.csv
```

Notes: `--conf` is the full path to the factory `SN15044540.conf` (HD `fx` 773.335, FHD `fx` 1546.67). `--score_dev_only` leaves the test-split fish untouched by Tests 1 and 2; drop it to score every fish of the held-out session. Metric everywhere: MAPE = mean over fish of |predicted - actual| / actual x 100.

## 3. Files (18 scripts)

| File | What it does | Used by |
|---|---|---|
| `mark_landmarks.py` | Marks keypoints on fish images and outputs a csv | Data cleaning |
| `convert_manifests.py` | Turns `final_rgb.csv` and `final_rgbd.csv` into one manifest; label sanity checks and QC flags; optional label fixes (`--fixes_csv`) | step 1 |
| `prepare_manifest.py` | Validates files and keypoints, fills `cm_per_px` proxy where missing, makes the test split and the 5 folds (grouped by fish) | step 1 |
| `repair_depth.py` | Optional. Repairs holes where the table shows through the fish in depth maps | step 1 (optional) |
| `fish_data.py` | Shared library: manifest loading, image, mask and depth readers, letterbox padding, heatmaps, augmentation, dataset, U-Net builder, keypoint and mask decoding | nearly everything |
| `train.py` | Stage 1 training: loss, schedule, validation, checkpoints. `--fold k` validates on fold k; `--fold -1` trains on all dev fish; `--exclude_sessions` drops a session | step 3 |
| `features.py` | `extract_features(mask, keypoints, cm_per_px)`: length, area, max height, dorsal height from a mask and two keypoints | Stage 2 scripts, tests |
| `weight_model.py` | Builds the hand-label feature table `features_gt_v2_belt_mode.csv` and defines the model feature sets, length calibration and ridge fit helpers. Its own report (cross-validation, `models.joblib`) is an older diagnostic | step 2; imported by the helpers |
| `rgb_perphoto_scale_test.py` | `load()` joins the manifest to the features and rescales the RGB photos to a per-photo scale; `fit_predict()` is the Stage 2 fit (calibration, log ridge, smearing) | all test scripts |
| `blind_session_test.py` | Helpers: `fish_depth_cm()` (median depth under a mask) and `lenstats()` | test scripts |
| `blind_session_rgb_test.py` | Helpers: `SETS` (the three feature sets) and `rescale()` (put features on the depth / fx scale) | test scripts |
| `intrinsics_check.py` | `read_fx()` reads `fx` from the factory `.conf` (raises a clear error if the file is missing) | test scripts |
| `scenario_compare.py` | Shared names (M, M2, M3) and the dot-chart helpers; run on its own it draws the same three tests with hand-label inputs (an upper bound) | `end_to_end_scenarios.py`, `final_test.py` |
| `show_prediction.py` | `predict()` runs the network on a photo (used by the tests); run on its own it draws a four-panel view | tests, step 6 |
| `end_to_end_scenarios.py` | **Tests 1, 2 and 3** with predictions only, plus the hand-label reference rows. Checks that all 7 networks exist and prints the training command for any missing one | step 4 |
| `final_test.py` | **Final hold-out test** on the 20 RGB-D test-split fish: MAPE, MAE (g, cm), bias, 95% bootstrap intervals for M, M2, M3. Requires `--confirm` | step 5 |
| `plot_end_to_end.py` | Side-by-side horizontal bar chart (weight MAPE per model, length MAPE per test); `--final_csv` adds the M3 final-test row | steps 4 and 5 |
| `show_overlay.py` | One image per fish: mask, snout and fork heatmaps, keypoints and the predicted length line in cm. `--mock_from_labels` draws it from hand labels | step 6 |
| `print_smear.py` | Prints the smearing factor, ridge alpha and standardized coefficients of the fitted models | step 6 |

Import structure: `fish_data` and `features` have no project dependencies. `weight_model` uses both. The `blind_session*`, `rgb_perphoto_scale_test` and `intrinsics_check` helpers build on `weight_model`. `scenario_compare` and `show_prediction` sit above them, and the three test and plot scripts at the top use all of the above.

## 4. Outputs

| Path | Written by | Contents |
|---|---|---|
| `manifest_prepared.csv` | `prepare_manifest.py` | One row per image, with `split` (dev or test), `fold`, `cm_per_px` |
| `results_final/features_gt_v2_belt_mode.csv` | `weight_model.py` | Hand-label features per image |
| `runs/<name>/last.pt`, `best.pt`, `history.json` | `train.py` | Network weights (`best.pt` only with a validation fold; use `last.pt`) and per-epoch loss, keypoint error, Dice |
| `results_final_dev/end_to_end_scenarios.csv` | `end_to_end_scenarios.py` | MAPE per test and model, predictions and hand-label rows |
| `results_final_dev/end_to_end_scenarios_fish.csv` | `end_to_end_scenarios.py` | Predicted features per scored fish |
| `results_final_dev/end_to_end_scenarios_{weight,length}.png` | `end_to_end_scenarios.py` | Per-metric dot charts |
| `results_final_dev/end_to_end_mape*.png` | `plot_end_to_end.py` | The side-by-side bar chart (with and without the final row) |
| `results_final_test/final_test_summary.csv`, `final_test_fish.csv` | `final_test.py` | Final MAPE, MAE, bias, intervals; per-fish predictions |
| `show_overlay/<id>_overlay.png` | `show_overlay.py` | Single-image overlay |
