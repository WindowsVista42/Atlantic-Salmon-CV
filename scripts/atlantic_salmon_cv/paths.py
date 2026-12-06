"""Repo-relative locations for data and generated outputs."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = REPO_ROOT / "outputs"
CONFIGS_DIR = REPO_ROOT / "configs"
# underwater calibration used by default for annotation (ZED Mini SN15044540, 720p, model A; docs/zed-calibration-notes.md)
PRIMARY_CALIBRATION = CONFIGS_DIR / "primary_SN15044540_HD720_underwater_A.yml"
