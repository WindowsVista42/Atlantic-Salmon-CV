"""STUB: summarize the fish measurement datasets (length, biomass, width, height) and IMET data.

To workshop: expected file formats/columns, which stats and plots we want (distributions,
missing values, image/measurement matching).
"""

import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="Dataset folder under data/")
    p.parse_args()
    raise NotImplementedError("Workshop the dataset format first.")


if __name__ == "__main__":
    main()
