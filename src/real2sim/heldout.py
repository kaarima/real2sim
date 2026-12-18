"""Held-out validation: do identified parameters predict a motion they were not fitted on?

A low fitting error only says the simulator can reproduce one clip. The real test is a
new clip of the same object: a different launch speed, drop height or release angle.

Physics (friction, damping, restitution, ...) carries over between clips; the initial
conditions (``Scene.initial_conditions``) do not, and on a real clip nobody measures
them exactly. So a forecast estimates only the initial conditions from the first part
of the new clip (``fit_fraction``, e.g. the first quarter), freezes the physics, and
predicts the rest. The error on the frames after that prefix, which nothing was fitted
to, is the held-out error.

Comparing it for three sets of physics gives an honest picture:

* **identified**: parameters fitted on a different clip (the thing being validated)
* **default**: the scene's defaults, i.e. an uncalibrated simulator
* **true** (synthetic data only): the floor set by noise and the short prefix
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .identify import TIME_OFFSET, Problem, identify
from .losses import trajectory_error
from .scenes import CameraSpec, Scene


@dataclass
class Forecast:
    predicted: np.ndarray  # (N, 2|3) prediction for the whole clip
    fit_frames: int  # frames used to estimate the initial conditions
    initial: dict[str, float]  # estimated initial conditions (and time_offset)
    error_fit: float  # RMS error on the fitted prefix (input units)
    error_future: float  # RMS error on the frames after it: the held-out error


def forecast(
    scene: Scene,
    physics: Mapping[str, float],
    observed: np.ndarray,
    fps: float,
    camera: CameraSpec | None = None,
    image_size: tuple[int, int] = (640, 480),
    fit_fraction: float = 0.25,
    initial: Sequence[str] | None = None,
    time_offset: bool = False,
    max_offset_frames: float = 2.0,
    max_evals: int = 400,
    seed: int = 0,
) -> Forecast:
    """Predict a new clip with frozen ``physics``.

    ``initial`` (default: all of the scene's initial conditions) are estimated from the
    first ``fit_fraction`` of ``observed``; physics values for them are ignored. With
    ``time_offset`` the start of the clip is estimated too (clips that don't begin
    exactly at the release), within +-``max_offset_frames``. ``observed`` is (N, 3) world positions or (N, 2) pixels
    together with ``camera``.
    """
    observed = np.asarray(observed, float)
    n = len(observed)
    m = min(n, max(3, int(round(fit_fraction * n))))
    names = list(scene.initial_conditions if initial is None else initial)
    if time_offset:
        names.append(TIME_OFFSET)
    fixed = {k: float(v) for k, v in physics.items() if k not in names}
    common = dict(free=names, fixed=fixed, fps=fps, camera=camera, image_size=image_size, max_offset_frames=max_offset_frames)
    full = Problem(scene, observed, **common)
    if names:
        prefix = Problem(scene, observed[:m], **common)
        result = identify(prefix, max_evals=max_evals, restarts=1, seed=seed)
        params = full.to_params(result.u)
    else:
        params = dict(fixed)
    predicted = full.predict(params)
    return Forecast(
        predicted=predicted,
        fit_frames=m,
        initial={k: params[k] for k in names},
        error_fit=trajectory_error(observed[:m], predicted[:m]),
        error_future=trajectory_error(observed[m:], predicted[m:]) if m < n else float("nan"),
    )


def compare(
    scene: Scene,
    candidates: Mapping[str, Mapping[str, float]],
    observed: np.ndarray,
    fps: float,
    **kwargs,
) -> dict[str, Forecast]:
    """:func:`forecast` the same clip with several physics sets, e.g.
    ``{"identified": fit.params, "default": scene.defaults()}``."""
    return {name: forecast(scene, physics, observed, fps, **kwargs) for name, physics in candidates.items()}
