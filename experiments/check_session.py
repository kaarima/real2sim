"""Check every recorded clip of a session (or one clip folder) right after filming.

For each clip: the tracker from clip.json, the release, time at rest, how much of the
motion was tracked, whether the phone moved or the exposure changed, frames the phone
dropped, repeated or spaced unevenly, and a check.png next to the video with the tracked path
drawn on the first frame. Film a take again
when it prints a warning. A clip that can't be checked at all (a typo in clip.json, no
video.mp4) is reported with the reason, and the other clips are still checked.

Usage:  python experiments/check_session.py data/real/<session>
        python experiments/check_session.py data/real/<session>/drop_01
"""

from __future__ import annotations

import argparse
from pathlib import Path

from real2sim.check import check_clip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    args = ap.parse_args()
    path = Path(args.path)
    folders = [path] if (path / "clip.json").exists() else [p.parent for p in sorted(path.rglob("clip.json"))]
    if not folders:
        raise SystemExit(f"no clip folders (with clip.json) under {path}")
    bad = 0
    for folder in folders:
        print(f"== {folder.name}")
        try:
            report = check_clip(folder)
        except (ValueError, FileNotFoundError) as e:
            bad += 1
            print(f"   can't check: {e}")
            continue
        bad += not report.ok
        print("   " + report.summary().replace("\n", "\n   "))
    print(f"{len(folders) - bad} of {len(folders)} clips OK (see check.png in each folder)")


if __name__ == "__main__":
    main()
