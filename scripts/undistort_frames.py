"""STUB: apply saved calibration (outputs/calibration/*.json) to frames or a video.

To workshop: undistort only vs. full stereo rectification, output format, and whether this
feeds depth reconstruction directly.
"""

import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("calibration", type=Path, help="Calibration JSON from calibrate_stereo.py")
    p.add_argument("frames", type=Path, help="Frame dir containing left/ and right/")
    p.parse_args()
    raise NotImplementedError("Workshop the output format first.")


if __name__ == "__main__":
    main()
