"""Joint identification: several clips of one object, shared physics, separate starts.

One clip of a bouncing ball can be explained almost as well by slightly different
physics with a slightly different launch: a 1 % lower restitution and a few mm more
drop height land the first bounces in nearly the same place. The fit then sits in a
narrow well next to the true one and the error compounds on a new clip.

A second clip with another drop height has a *different* trade-off between the two,
so only the true physics explains both. :class:`JointProblem` stacks several
:class:`~real2sim.identify.Problem` s that share some parameters (``shared``: friction,
restitution, drag, ...) and keep others per clip (``local``: initial conditions and,
for clips that don't start exactly at the release, ``time_offset``).

The search vector is ``[shared | local of clip 0 | local of clip 1 | ...]`` in the same
normalised unit box as a single problem, so CMA-ES and Levenberg-Marquardt run on it
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np

from . import cmaes
from .gradient import levenberg_marquardt
from .identify import TIME_OFFSET, Problem, identify_curriculum


@dataclass
class JointProblem:
    """Several clips fitted together.

    Each element of ``clips`` is a :class:`Problem` whose ``free`` list is exactly
    ``shared + local[k]`` (built with :meth:`build`). The loss is the frame-weighted
    mean of the clips' losses, so a long clip counts more than a short one, and a clip
    with ``n`` frames weighs the same whether it is fitted alone or with others.
    """

    clips: Sequence[Problem]
    shared: Sequence[str]

    def __post_init__(self):
        self.clips = list(self.clips)
        self.shared = list(self.shared)
        ns = len(self.shared)
        self.local = []
        for p in self.clips:
            if list(p.free[:ns]) != self.shared:
                raise ValueError(f"each clip's free list must start with {self.shared}, got {list(p.free)}")
            self.local.append(list(p.free[ns:]))
        frames = np.array([len(p.observed) for p in self.clips], float)
        self.weights = frames / frames.sum()
        # slices of the joint vector belonging to each clip's local parameters
        self._slices, start = [], ns
        for loc in self.local:
            self._slices.append(slice(start, start + len(loc)))
            start += len(loc)
        self.size = start
        self.n_evals = 0

    @classmethod
    def build(
        cls,
        scene,
        observed: Sequence[np.ndarray],
        shared: Sequence[str],
        local: Sequence[str] | Sequence[Sequence[str]],
        fixed: Mapping[str, float] | None = None,
        **problem_kwargs,
    ) -> "JointProblem":
        """One :class:`Problem` per observation. ``local`` is either one list for every
        clip or one list per clip (e.g. ``time_offset`` only where the start was
        detected automatically). ``problem_kwargs`` (fps, camera, image_size, ...) are
        shared by all clips."""
        if len(local) and isinstance(local[0], str):
            local = [list(local)] * len(observed)
        if len(local) != len(observed):
            raise ValueError("need one local list per clip")
        clips = [
            Problem(scene, obs, free=list(shared) + list(loc), fixed=dict(fixed or {}), **problem_kwargs)
            for obs, loc in zip(observed, local)
        ]
        return cls(clips, shared)

    # -- joint vector <-> per-clip vectors -----------------------------------------
    def clip_u(self, u: Sequence[float], k: int) -> np.ndarray:
        u = np.asarray(u, float)
        return np.concatenate([u[: len(self.shared)], u[self._slices[k]]])

    def join(self, shared_u: Sequence[float], clip_us: Sequence[Sequence[float]]) -> np.ndarray:
        """Joint vector from the shared part and each clip's *local* part."""
        return np.concatenate([np.asarray(shared_u, float)] + [np.asarray(c, float) for c in clip_us])

    def shared_params(self, u: Sequence[float]) -> dict[str, float]:
        """Physics in physical units (the clips' ``fixed`` values plus the shared estimates)."""
        p = self.clips[0].to_params(self.clip_u(u, 0))
        return {k: v for k, v in p.items() if k not in self.local[0] and k != TIME_OFFSET}

    def clip_params(self, u: Sequence[float], k: int) -> dict[str, float]:
        """Everything clip ``k`` is simulated with, including its ``time_offset`` if free."""
        return self.clips[k].to_params(self.clip_u(u, k))

    # -- objective ------------------------------------------------------------------
    def losses(self, u: Sequence[float]) -> np.ndarray:
        return np.array([p(self.clip_u(u, k)) for k, p in enumerate(self.clips)])

    def __call__(self, u: Sequence[float]) -> float:
        self.n_evals += 1
        return float(self.weights @ self.losses(u))

    def residuals(self, u: Sequence[float]) -> np.ndarray:
        """Stacked residuals with r @ r == the joint position loss."""
        self.n_evals += 1
        return np.concatenate(
            [np.sqrt(w) * p.residuals(self.clip_u(u, k)) for k, (w, p) in enumerate(zip(self.weights, self.clips))]
        )

    def prefix(self, fraction: float) -> "JointProblem":
        """The same problem on the first ``fraction`` of every clip."""
        clips = [replace(p, observed=p.observed[: max(3, int(round(fraction * len(p.observed))))]) for p in self.clips]
        return JointProblem(clips, self.shared)


@dataclass
class JointIdentification:
    physics: dict[str, float]  # shared parameters (plus fixed values), physical units
    clips: list[dict[str, float]]  # per clip: everything it is simulated with
    loss: float  # joint (frame-weighted) loss
    clip_losses: np.ndarray
    evals: int
    u: np.ndarray
    starts: dict[str, float]  # joint loss at each starting point that was tried


def identify_joint(
    problem: JointProblem,
    *,
    curriculum: Sequence[float] | None = None,
    single_evals: int = 600,
    joint_evals: int = 1500,
    sigma0: float = 0.05,
    polish: bool = True,
    seed: int = 0,
) -> JointIdentification:
    """Fit several clips together, starting from each clip's own fit.

    1. Every clip is fitted alone (shared + local parameters), with the ``curriculum``
       of growing prefixes for contact scenes. This gives each clip a good launch.
    2. Each clip's physics is tried as the shared starting point, combined with every
       clip's own launch; the best start is kept. The single fits are in different
       wells next to the truth, and one of them is usually closer.
    3. CMA-ES on the joint vector from that start, with a small step (``sigma0``):
       the wells are narrow but close together.
    4. Levenberg-Marquardt ``polish`` on the stacked residuals.
    """
    ns = len(problem.shared)
    singles = []
    used = 0
    for k, p in enumerate(problem.clips):
        fit = identify_curriculum(p, curriculum or (1.0,), max_evals=single_evals, restarts=1, seed=seed + 101 * k)
        singles.append(fit.u)
        used += fit.evals

    local_us = [u[ns:] for u in singles]
    starts = {}
    best_u, best_f = None, np.inf
    for k, u in enumerate(singles):
        cand = problem.join(u[:ns], local_us)
        f = problem(cand)
        starts[f"physics of clip {k}"] = f
        if f < best_f:
            best_u, best_f = cand, f
    used += len(singles)

    stages = curriculum or (1.0,)
    x = best_u
    for i, frac in enumerate(stages):
        sub = problem.prefix(frac) if frac < 1.0 else problem
        res = cmaes.minimize(
            sub,
            x,
            sigma0 if i == 0 else sigma0 / 2,
            bounds=(0.0, 1.0),
            seed=seed + i,
            max_evals=joint_evals,
            tol_x=1e-6,
            tol_f=1e-14,
        )
        used += res.evals
        x = res.x
    f = problem(x)
    used += 1
    if best_f < f:  # CMA-ES never evaluates its start; a short run can end above it
        x, f = best_u, best_f
    if polish:
        lm = levenberg_marquardt(problem.residuals, x, max_evals=20 * (problem.size + 1))
        used += lm.evals
        if lm.f < f:
            x, f = lm.x, lm.f
    return JointIdentification(
        physics=problem.shared_params(x),
        clips=[problem.clip_params(x, k) for k in range(len(problem.clips))],
        loss=float(f),
        clip_losses=problem.losses(x),
        evals=used,
        u=np.asarray(x),
        starts=starts,
    )
