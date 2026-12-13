"""System identification: find scene parameters whose rollout matches an observed motion.

Parameters are optimised in a normalised space u in [0, 1]^k (log-uniform for scale
parameters, see :class:`~real2sim.scenes.ParamSpec`), so one CMA-ES step size works
for masses, friction coefficients and gains alike.

Observations are either world positions (N, 3) of the tracked point or pixel tracks
(N, 2) together with the :class:`~real2sim.scenes.CameraSpec` that produced them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from . import cmaes
from .losses import LOSSES
from .render import project
from .scenes import CameraSpec, Scene


@dataclass
class Problem:
    scene: Scene
    observed: np.ndarray  # (N, 3) world positions or (N, 2) pixels
    free: Sequence[str]  # parameters to identify
    fixed: Mapping[str, float] = field(default_factory=dict)  # known values (others: defaults)
    fps: float = 60.0
    loss: str = "position"
    camera: CameraSpec | None = None  # set for pixel observations
    image_size: tuple[int, int] = (640, 480)

    def __post_init__(self):
        self.observed = np.asarray(self.observed, float)
        self.specs = [self.scene.spec(n) for n in self.free]
        self.duration = (len(self.observed) - 1) / self.fps
        if self.observed.shape[1] == 2 and self.camera is None:
            raise ValueError("pixel observations need the camera")
        self.n_evals = 0

    # -- parameter <-> unit space ---------------------------------------------------
    def to_params(self, u: Sequence[float]) -> dict[str, float]:
        p = dict(self.fixed)
        p.update({s.name: s.from_unit(float(x)) for s, x in zip(self.specs, u)})
        return p

    def to_unit(self, params: Mapping[str, float]) -> np.ndarray:
        return np.array([s.to_unit(params[s.name]) for s in self.specs])

    # -- objective ------------------------------------------------------------------
    def predict(self, params: Mapping[str, float]) -> np.ndarray:
        traj = self.scene.rollout(params, duration=self.duration, fps=self.fps)
        if self.observed.shape[1] == 2:
            w, h = self.image_size
            return project(self.camera, traj.pos, w, h)
        return traj.pos

    def __call__(self, u: Sequence[float]) -> float:
        self.n_evals += 1
        try:
            pred = self.predict(self.to_params(u))
        except Exception:  # simulator blew up for extreme parameters
            return float("inf")
        if not np.all(np.isfinite(pred)):
            return float("inf")
        return LOSSES[self.loss](pred, self.observed, 1.0 / self.fps)


@dataclass
class Identification:
    params: dict[str, float]  # all parameters used for the best rollout
    estimate: dict[str, float]  # just the free ones
    loss: float
    evals: int
    u: np.ndarray
    history: list[tuple[int, float]]
    stop: dict


def identify(
    problem: Problem,
    *,
    x0: Sequence[float] | None = None,
    sigma0: float = 0.25,
    popsize: int | None = None,
    max_evals: int = 1500,
    restarts: int = 0,
    seed: int | None = None,
    target_loss: float | None = None,
) -> Identification:
    """Run CMA-ES in the unit box, with optional IPOP restarts.

    The first run starts at ``x0`` (default: centre of the box). Each restart starts
    from a uniformly random point with twice the previous population size, which
    helps on the rugged losses produced by contacts (bounces, stick-slip).
    ``max_evals`` is the budget per run. The best run wins.
    """
    k = len(problem.specs)
    rng = np.random.default_rng(seed)
    start = np.full(k, 0.5) if x0 is None else np.asarray(x0, float)
    lam = popsize or 4 + int(3 * np.log(k))
    best: Identification | None = None
    history: list[tuple[int, float]] = []
    used = 0
    for run in range(restarts + 1):
        res = cmaes.minimize(
            problem,
            start,
            sigma0,
            bounds=(0.0, 1.0),
            popsize=lam,
            seed=int(rng.integers(2**31)),
            max_evals=max_evals,
            tol_x=1e-6,
            tol_f=1e-14,
            target_f=target_loss,
        )
        best_so_far = best.loss if best else np.inf
        history += [(used + e, min(f, best_so_far)) for e, f in res.history]
        used += res.evals
        if best is None or res.f < best.loss:
            params = problem.to_params(res.x)
            best = Identification(
                params=params,
                estimate={n: params[n] for n in problem.free},
                loss=res.f,
                evals=used,
                u=res.x,
                history=history,
                stop=res.stop,
            )
        if target_loss is not None and best.loss <= target_loss:
            break
        start = rng.uniform(0.1, 0.9, size=k)
        lam *= 2
    best.evals = used
    best.history = history
    return best


def hessian(f, u: np.ndarray, h: float = 1e-2) -> np.ndarray:
    """Central finite-difference Hessian of ``f`` at ``u`` (steps clipped to the unit box)."""
    u = np.asarray(u, float)
    k = len(u)
    H = np.zeros((k, k))
    f0 = f(u)

    def shifted(i, si, j=None, sj=0.0):
        v = u.copy()
        v[i] += si
        if j is not None:
            v[j] += sj
        return f(v)

    # keep the stencil inside [0, 1]
    c = np.clip(u, h, 1 - h)
    if not np.allclose(c, u):
        u = c
        f0 = f(u)
    for i in range(k):
        H[i, i] = (shifted(i, h) - 2 * f0 + shifted(i, -h)) / h**2
        for j in range(i + 1, k):
            H[i, j] = H[j, i] = (
                shifted(i, h, j, h) - shifted(i, h, j, -h) - shifted(i, -h, j, h) + shifted(i, -h, j, -h)
            ) / (4 * h**2)
    return H


@dataclass
class Sloppiness:
    """Eigen-analysis of the loss Hessian in the normalised parameter space.

    Small eigenvalues are "sloppy" directions: parameter combinations the observed
    motion cannot pin down (e.g. scaling every mass, gain and damping together).
    """

    eigenvalues: np.ndarray  # ascending
    eigenvectors: np.ndarray  # columns, in unit-space coordinates
    specs: list

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.specs]

    def relative(self) -> np.ndarray:
        """Eigenvalues divided by the largest one (1 = stiffest direction)."""
        return self.eigenvalues / self.eigenvalues.max()

    def natural_direction(self, k: int = 0) -> np.ndarray:
        """Eigenvector ``k`` in natural coordinates: d(log x) for log params, dx otherwise."""
        v = self.eigenvectors[:, k].copy()
        for i, s in enumerate(self.specs):
            v[i] *= np.log(s.high / s.low) if s.log else (s.high - s.low)
        return v / v[np.argmax(np.abs(v))]

    def describe(self, k: int = 0, tol: float = 0.1) -> str:
        """Human-readable combination for eigenvector ``k`` (0 = sloppiest).

        For log parameters the coefficient multiplies log(x): "+1 log(mass) +1 log(kp)"
        means scaling mass and kp by the same factor leaves the motion unchanged.
        """
        v = self.natural_direction(k)
        terms = []
        for s, c in zip(self.specs, v):
            if abs(c) >= tol:
                terms.append(f"{c:+.2f} {'log ' if s.log else ''}{s.name}")
        return ", ".join(terms)


def jacobian(problem: Problem, u: Sequence[float], h: float = 1e-3) -> np.ndarray:
    """Central-difference Jacobian of the flattened prediction w.r.t. unit-space parameters."""
    u = np.clip(np.asarray(u, float), h, 1 - h)
    cols = []
    for i in range(len(u)):
        e = np.zeros_like(u)
        e[i] = h
        plus = problem.predict(problem.to_params(u + e))
        minus = problem.predict(problem.to_params(u - e))
        cols.append(((plus - minus) / (2 * h)).ravel())
    return np.stack(cols, axis=1)


def sloppiness(problem: Problem, u: Sequence[float], h: float = 1e-3) -> Sloppiness:
    """Eigen-analysis of the Gauss-Newton Hessian 2 J^T J / N at ``u``.

    Uses the Jacobian of the predicted trajectory rather than second differences of
    the loss: it needs only 2k rollouts, is positive semi-definite, and an exact
    symmetry of the model shows up as an (almost) exactly zero eigenvalue.
    """
    J = jacobian(problem, u, h)
    n_frames = len(problem.observed)
    H = 2.0 * J.T @ J / n_frames
    w, V = np.linalg.eigh(H)
    return Sloppiness(eigenvalues=w, eigenvectors=V, specs=list(problem.specs))
