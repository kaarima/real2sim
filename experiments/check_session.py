"""Check every recorded clip of a session (or one clip folder) right after filming.

For each clip: the tracker from clip.json, the release, time at rest, how much of the
motion was tracked, whether the phone moved or the exposure changed, and a check.png
next to the video with the tracked path drawn on the first frame. Film a take again
when it prints a warning.

Usage:  python experiments/check_session.py data/real/<session>
        python experiments/check_session.py data/real/<session>/drop_01
"""

from __future__ import annotations

import argparse
from pathlib import Path

from real2sim.check import check_clip
from real2sim.data import find_clips


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    args = ap.parse_args()
    path = Path(args.path)
    folders = [path] if (path / "clip.json").exists() else [c.path for c in find_clips(path)]
    if not folders:
        raise SystemExit(f"no clip folders (with clip.json) under {path}")
    bad = 0
    for folder in folders:
        report = check_clip(folder)
        bad += not report.ok
        print(f"== {folder.name}")
        print("   " + report.summary().replace("\n", "\n   "))
    print(f"{len(folders) - bad} of {len(folders)} clips OK (see check.png in each folder)")


if __name__ == "__main__":
    main()
