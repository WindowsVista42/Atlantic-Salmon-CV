"""Scan a ZED recording for frames where the calibration board is fully visible, and cache the result.

Usage:
    uv run python scripts/scan_board.py "data/Calibrations and Video 10_30_2026/water far acrylyc box.svo2"

Samples every --step frames (plus the frames of any PNGs already extracted from this recording in
--extra-from, so the review UI knows where those boards are). Detection is on unrectified images.
Resumable: frames already in the output JSON are skipped. Review the result with
scripts/review_candidates.py.
"""

import argparse
from pathlib import Path

from tqdm import tqdm

from atlantic_salmon_cv.board_scan import load_scan, save_scan, scan
from atlantic_salmon_cv.paths import DATA_DIR, OUTPUTS_DIR
from atlantic_salmon_cv.zed_io import SvoReader


def existing_frames(folder: Path, stem: str) -> list[int]:
    """Frame numbers of `<stem>_<frame>_unrect_left.png` files already extracted."""
    out = []
    for p in folder.glob(f"{stem}_*_unrect_left.png"):
        digits = p.name[len(stem) + 1:].split("_")[0]
        if digits.isdigit():
            out.append(int(digits))
    return out


def scan_path_for(svo: Path) -> Path:
    return OUTPUTS_DIR / "board_scan" / f"{svo.stem}.json"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("svo", type=Path)
    p.add_argument("--step", type=int, default=10, help="sample every N frames (default 10)")
    p.add_argument("--extra-from", type=Path, default=DATA_DIR / "acrylic_calib",
                   help="folder of already extracted frames to include (default data/acrylic_calib)")
    args = p.parse_args()

    out = scan_path_for(args.svo)
    data = load_scan(out)
    done = set(data.get("scanned", []))
    extra = existing_frames(args.extra_from, args.svo.stem) if args.extra_from.exists() else []

    bar = tqdm(total=None, desc=args.svo.name)

    def progress(n, total):
        bar.total = total
        bar.n = n
        bar.refresh()

    records = scan(args.svo, args.step, extra_frames=extra, done=done, progress=progress)
    bar.close()

    reader = SvoReader(args.svo)
    data.update({"svo": args.svo.name, "step": args.step, "width": reader.width, "height": reader.height,
                 "fps": reader.fps, "num_frames": reader.num_frames})
    reader.close()
    data["records"] = data.get("records", []) + [r for r in records if r.get("left") or r.get("corrupt")]
    data["scanned"] = sorted(done | {r["frame"] for r in records})
    save_scan(out, data)
    found = [r for r in data["records"] if r.get("left")]
    both = [r for r in found if r.get("both")]
    print(f"{len(data['scanned'])} frames scanned: board in left eye {len(found)}, in both eyes {len(both)}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
