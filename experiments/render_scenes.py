"""Render all parameterized scenes side by side into one small GIF (docs/media/scenes.gif).

Usage:  MUJOCO_GL=egl python experiments/render_scenes.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

from real2sim.render import save_gif, synthetic_video  # noqa: E402
from real2sim.scenes import SCENES  # noqa: E402

FPS = 15
DURATION = 3.0
W, H = 200, 150
OUT = Path(__file__).resolve().parents[1] / "docs" / "media" / "scenes.gif"


def main():
    tiles = []
    for scene in SCENES.values():
        frames, _, _ = synthetic_video(scene, duration=DURATION, fps=FPS, width=W, height=H)
        tiles.append(frames)
    n = min(len(t) for t in tiles)
    sep = np.full((n, H, 3, 3), 255, np.uint8)
    row = []
    for t in tiles:
        row += [t[:n], sep]
    montage = np.concatenate(row[:-1], axis=2)
    save_gif(montage, OUT, fps=FPS)
    print(OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
