# data/

Contents are gitignored (only this file and `.gitkeep` are tracked). Copy data from Box manually.

Suggested layout:

```
data/
  zed_calibration/        # ZED Mini calibration recordings (see docs/ZED Mini Calibration Capture.pdf)
    <recording>.svo2      # whichever recordings you keep, e.g. case3_near.svo2, case3_far.svo2
    SN<serial>.conf       # factory calibration copied from C:\ProgramData\Stereolabs\settings
    distances.txt         # measured near/far distances per recording (optional but recommended)
  tank_video/             # in-tank recordings with fish
  new_capture/            # new dataset: length, biomass, width, height + side-view photos
  imet_historical/        # historical IMET datasets
```

Generated results (extracted frames, calibration JSON) go to `outputs/`, not here.
