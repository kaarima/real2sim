"""Held-out validation: does a calibrated simulator predict a motion it was not fitted on?

A good fit to the clips you calibrated on proves little: with enough free parameters
any simulator can trace one trajectory. The real test is a new clip of the same object,
started differently (faster push, higher drop, wider swing). Its start (launch speed,
drop height, release angle, exact release time) is new information, so it is fitted
from the first part of the clip only (the ``warmup``) with the physics held fixed; the
rest of the clip is then a pure prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import numpy as np

from .identify import Problem, identify
from .losses import trajectory_error


@dataclass
class HeldOut:
    physics: dict[str, float]  # parameters held fixed (from the calibration)
    start: dict[str, float]  # per-clip parameters fitted on the warmup
    params: dict[str, float]  # everything used for the prediction (incl. time_offset)
    observed: np.ndarray  # (N, D)
    predicted: np.ndarray  # (N, D)
    warmup_frames: int

    @property
    def rmse_warmup(self) -> float:
        """RMS error on the frames used to fit the start (should be at the noise level)."""
        w = self.warmup_frames
        return trajectory_error(self.observed[:w], self.predicted[:w])

    @property
    def rmse_future(self) -> float:
        """RMS error on the predicted part of the clip, the number that matters."""
        w = self.warmup_frames
        return trajectory_error(self.observed[w:], self.predicted[w:])

    @property
    def final_error(self) -> float:
        """Distance between prediction and observation at the last observed frame."""
        found = np.where(np.all(np.isfinite(self.observed), axis=1))[0]
        i = found[-1]
        return float(np.linalg.norm(self.predicted[i] - self.observed[i]))


def predict_heldout(
    problem: Problem,
    physics: Mapping[str, float],
    warmup: float = 0.25,
    max_evals: int = 400,
    seed: int | None = 0,
) -> HeldOut:
    """Predict the held-out clip in ``problem`` with the calibrated ``physics``.

    ``problem`` is set up like any clip (its ``free`` lists what is unknown for it);
    parameters found in ``physics`` are fixed to those values and the rest (the clip's
    own start) is fitted on the first ``warmup`` fraction of the frames.
    """
    fixed = {**problem.fixed, **physics}
    own = [n for n in problem.free if n not in physics]
    clip = replace(problem, free=own, fixed=fixed)
    if own:
        fit = identify(clip.prefix(warmup), max_evals=max_evals, seed=seed)
        params = clip.to_params(fit.u)
    else:
        params = clip.to_params([])
    m = len(clip.prefix(warmup).observed)
    return HeldOut(
        physics=dict(physics),
        start={n: params[n] for n in own},
        params=params,
        observed=clip.observed,
        predicted=clip.predict(params),
        warmup_frames=m if own else 0,
    )
