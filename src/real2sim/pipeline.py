"""End-to-end calibration: video frames -> marker track -> identified scene parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .identify import Identification, Posterior, Problem, identify, identify_curriculum, laplace
from .scenes import CameraSpec, Scene
from .tracking import ColorSpec, Track, track_marker


@dataclass
class Calibration:
    track: Track
    problem: Problem
    result: Identification
    posterior: Posterior

    @property
    def params(self) -> dict[str, float]:
        return self.result.params

    @property
    def rmse_px(self) -> float:
        return float(np.sqrt(self.result.loss / 2))


def calibrate_from_frames(
    frames: np.ndarray,
    fps: float,
    scene: Scene,
    camera: CameraSpec,
    free: Sequence[str],
    fixed: Mapping[str, float] | None = None,
    color: ColorSpec | None = None,
    loss: str = "position",
    max_evals: int = 1500,
    restarts: int = 1,
    seed: int = 0,
    curriculum: Sequence[float] | None = None,
) -> Calibration:
    """Track the scene's marker in ``frames`` and fit ``free`` parameters to the pixel track.

    Assumes frame 0 is the start of the simulated motion and the camera is known.
    ``curriculum`` (e.g. ``(0.4, 0.7, 1.0)``) fits growing prefixes of the track first,
    which helps for bounces and other contact-rich motions.
    """
    h, w = frames.shape[1:3]
    track = track_marker(frames, fps, color=color)
    problem = Problem(
        scene, track.raw, free=list(free), fixed=dict(fixed or {}), fps=fps, loss=loss, camera=camera, image_size=(w, h)
    )
    if curriculum:
        result = identify_curriculum(problem, curriculum, max_evals=max_evals, restarts=restarts, seed=seed)
    else:
        result = identify(problem, max_evals=max_evals, restarts=restarts, seed=seed)
    posterior = laplace(problem, result.u)
    return Calibration(track=track, problem=problem, result=result, posterior=posterior)
