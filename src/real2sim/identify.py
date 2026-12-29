"""System identification: find scene parameters whose rollout matches an observed motion.

Parameters are optimised in a normalised space u in [0, 1]^k (log-uniform for scale
parameters, see :class:`~real2sim.scenes.ParamSpec`), so one CMA-ES step size works
for masses, friction coefficients and gains alike.

Observations are either world positions (N, 3) of the tracked point or pixel tracks
(N, 2) together with the :class:`~real2sim.scenes.CameraSpec` that produced them.

Besides the scene's own parameters, ``free`` may contain ``"time_offset"``: the sim time
(seconds) of the first observed frame, i.e. negative when the clip starts a little
before the release and positive when it starts after it. A real
clip's first frame never falls exactly on the release, and at 30 fps half a frame of
mismatch is enough to bias a fitted velocity or drop height.

Frames are taken as evenly spaced at ``fps`` unless the problem is given ``times``: the
time of each observed frame (seconds), as the video file stamps them. A phone that drops
frames or films at a variable rate then still lines up with the sim, frame by frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from . import cmaes
from .losses import LOSSES
from .render import project
from .scenes import CameraSpec, ParamSpec, Scene

TIME_OFFSET = "time_offset"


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
    max_offset_frames: float = 1.0  # search range of "time_offset", in frames
    target: str | None = None  # site the observations follow (scene.targets); None: scene.tracked
    times: np.ndarray | None = None  # time of each observed frame (s); None: i / fps

    def __post_init__(self):
        self.observed = np.asarray(self.observed, float)
        self.specs = [self._spec(n) for n in self.free]
        if self.times is not None:
            t = np.asarray(self.times, float)
            if t.shape != (len(self.observed),):
                raise ValueError(f"{len(t)} frame times for {len(self.observed)} observed frames")
            if np.any(np.diff(t) <= 0):
                raise ValueError("frame times must increase")
            self.times = t - t[0]  # the first observed frame is t = 0 (before time_offset)
        self.duration = (len(self.observed) - 1) / self.fps if self.times is None else float(self.times[-1])
        if self.observed.shape[1] == 2 and self.camera is None:
            raise ValueError("pixel observations need the camera")
        self.scene.site(self.target)  # raise early on a site the scene doesn't have
        self.n_evals = 0

    def _spec(self, name: str) -> ParamSpec:
        if name == TIME_OFFSET:
            m = self.max_offset_frames / self.fps
            return ParamSpec(TIME_OFFSET, 0.0, -m, m, unit="s")
        return self.scene.spec(name)

    # -- parameter <-> unit space ---------------------------------------------------
    def to_params(self, u: Sequence[float]) -> dict[str, float]:
        p = dict(self.fixed)
        p.update({s.name: s.from_unit(float(x)) for s, x in zip(self.specs, u)})
        return p

    def to_unit(self, params: Mapping[str, float]) -> np.ndarray:
        return np.array([s.to_unit(params[s.name]) for s in self.specs])

    # -- objective ------------------------------------------------------------------
    def predict(self, params: Mapping[str, float]) -> np.ndarray:
        params = dict(params)
        offset = params.pop(TIME_OFFSET, 0.0)
        if offset == 0.0 and self.times is None:
            pos = self.scene.rollout(params, duration=self.duration, fps=self.fps, target=self.target).pos
        else:
            pos = self._shifted(params, offset)
        if self.observed.shape[1] == 2:
            w, h = self.image_size
            return project(self.camera, pos, w, h)
        return pos

    def _shifted(self, params: Mapping[str, float], offset: float, oversample: int = 8) -> np.ndarray:
        """Positions at the frame times plus ``offset``. The sim is sampled ``oversample``
        times per frame and interpolated linearly; before t = 0 the object is at its start."""
        dt = self.scene.timestep
        substeps = max(1, int(1.0 / (oversample * self.fps * dt)))  # sample on whole physics steps
        duration = self.duration + abs(offset) + 1 / self.fps
        traj = self.scene.rollout(params, duration=duration, fps=1.0 / (substeps * dt), target=self.target)
        t = self.frame_times + offset
        return np.stack([np.interp(t, traj.t, traj.pos[:, k]) for k in range(3)], axis=1)

    @property
    def frame_times(self) -> np.ndarray:
        """Time of each observed frame (s), the first at 0."""
        return np.arange(len(self.observed)) / self.fps if self.times is None else self.times

    @property
    def step(self) -> float | np.ndarray:
        """The frame spacing the losses differentiate with: 1 / fps, or the frame times."""
        return 1.0 / self.fps if self.times is None else self.times

    def __call__(self, u: Sequence[float]) -> float:
        self.n_evals += 1
        try:
            pred = self.predict(self.to_params(u))
        except Exception:  # simulator blew up for extreme parameters
            return float("inf")
        if not np.all(np.isfinite(pred)):
            return float("inf")
        return LOSSES[self.loss](pred, self.observed, self.step)


    def residuals(self, u: Sequence[float]) -> np.ndarray:
        """Residual vector r with r @ r == position loss (NaN observations contribute 0)."""
        self.n_evals += 1
        valid = np.all(np.isfinite(self.observed), axis=1)
        try:
            pred = self.predict(self.to_params(u))
        except Exception:
            pred = np.full_like(self.observed, np.nan)
        diff = np.where(valid[:, None], pred - np.nan_to_num(self.observed), 0.0)
        diff = np.where(np.isfinite(diff), diff, 1e3)  # simulator blew up: huge residual
        return diff.ravel() / np.sqrt(max(1, valid.sum()))


    def prefix(self, fraction: float) -> "Problem":
        """The same problem on the first ``fraction`` of the observed frames (at least 3)."""
        from dataclasses import replace

        m = max(3, int(round(fraction * len(self.observed))))
        return replace(self, observed=self.observed[:m], times=None if self.times is None else self.times[:m])


def clip_name(name: str, clip: int) -> str:
    """Name of a per-clip parameter in a :class:`JointProblem`, e.g. ``initial_velocity[1]``."""
    return f"{name}[{clip}]"


def is_time_offset(name: str) -> bool:
    return name == TIME_OFFSET or name.startswith(TIME_OFFSET + "[")


class JointProblem:
    """Several clips of the same object, fitted together.

    Physical parameters (friction, restitution, damping, ...) are ``shared``: one value
    for all clips. Everything else a clip's :class:`Problem` has free (launch speed,
    drop height, start angle, ``time_offset``) belongs to that clip alone and is named
    ``name[i]``. One clip often can't separate two effects that another clip, started
    differently, can: a pendulum's viscous and dry friction both damp a single swing,
    but they scale differently with amplitude.

    The joint problem has the same interface as :class:`Problem` (``specs``,
    ``to_params``, ``predict``, ``observed``, callable loss), so :func:`identify`,
    :func:`identify_curriculum`, :func:`sloppiness` and :func:`laplace` work on it.
    The loss is the frame-weighted mean of the clips' losses.
    """

    def __init__(self, problems: Sequence[Problem], shared: Sequence[str]):
        self.problems = list(problems)
        self.shared = list(shared)
        if not self.problems:
            raise ValueError("need at least one clip")
        dims = {p.observed.shape[1] for p in self.problems}
        if len(dims) != 1:
            raise ValueError("all clips must be observed the same way (all pixels or all 3D)")
        for i, p in enumerate(self.problems):
            missing = set(self.shared) - set(p.free)
            if missing:
                raise ValueError(f"clip {i} does not have the shared parameters {sorted(missing)} free")
        first = {s.name: s for s in self.problems[0].specs}
        self.own = [[n for n in p.free if n not in self.shared] for p in self.problems]
        self.specs = [first[n] for n in self.shared]
        for i, (p, own) in enumerate(zip(self.problems, self.own)):
            by_name = {s.name: s for s in p.specs}
            self.specs += [replace_spec(by_name[n], clip_name(n, i)) for n in own]
        self.free = [s.name for s in self.specs]
        self.observed = np.concatenate([p.observed for p in self.problems])
        self.n_evals = 0

    @property
    def scene(self) -> Scene:
        return self.problems[0].scene

    def to_params(self, u: Sequence[float]) -> dict[str, float]:
        return {s.name: s.from_unit(float(x)) for s, x in zip(self.specs, u)}

    def to_unit(self, params: Mapping[str, float]) -> np.ndarray:
        return np.array([s.to_unit(params[s.name]) for s in self.specs])

    def clip_params(self, params: Mapping[str, float], clip: int) -> dict[str, float]:
        """Parameters of one clip in its own names (its fixed values, shared, own)."""
        p = dict(self.problems[clip].fixed)
        p.update({n: params[n] for n in self.shared})
        p.update({n: params[clip_name(n, clip)] for n in self.own[clip]})
        return p

    def shared_params(self, params: Mapping[str, float]) -> dict[str, float]:
        return {n: params[n] for n in self.shared}

    def predict(self, params: Mapping[str, float]) -> np.ndarray:
        return np.concatenate([p.predict(self.clip_params(params, i)) for i, p in enumerate(self.problems)])

    def __call__(self, u: Sequence[float]) -> float:
        self.n_evals += 1
        params = self.to_params(u)
        total, frames = 0.0, 0
        for i, p in enumerate(self.problems):
            try:
                pred = p.predict(self.clip_params(params, i))
            except Exception:
                return float("inf")
            if not np.all(np.isfinite(pred)):
                return float("inf")
            n = int(np.all(np.isfinite(p.observed), axis=1).sum())
            total += n * LOSSES[p.loss](pred, p.observed, p.step)
            frames += n
        return total / max(frames, 1)

    def prefix(self, fraction: float) -> "JointProblem":
        """The joint problem on the first ``fraction`` of every clip."""
        return JointProblem([p.prefix(fraction) for p in self.problems], self.shared)


def replace_spec(spec: ParamSpec, name: str) -> ParamSpec:
    from dataclasses import replace

    return replace(spec, name=name)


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
                params={k: v for k, v in params.items() if not is_time_offset(k)},  # scene parameters only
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


def identify_curriculum(
    problem: Problem,
    fractions: Sequence[float] = (0.4, 0.7, 1.0),
    *,
    sigma0: float = 0.25,
    refine_sigma: float = 0.05,
    max_evals: int = 600,
    restarts: int = 0,
    seed: int | None = None,
) -> Identification:
    """Fit growing prefixes of the observation, warm-starting each stage.

    Contacts make long-horizon losses rugged: a tiny change in restitution shifts the
    third bounce by a whole frame, so the loss has many narrow local minima. The first
    fraction of the motion has a much smoother loss; fitting it first lands CMA-ES in
    the right basin, and later stages only refine (small ``refine_sigma``).
    """
    x0 = None
    used = 0
    history: list[tuple[int, float]] = []
    result: Identification | None = None
    for stage, frac in enumerate(fractions):
        sub = problem.prefix(frac)
        result = identify(
            sub,
            x0=x0,
            sigma0=sigma0 if stage == 0 else refine_sigma,
            max_evals=max_evals,
            restarts=restarts if stage == 0 else 0,
            seed=None if seed is None else seed + stage,
        )
        history += [(used + e, f) for e, f in result.history]
        used += result.evals
        x0 = result.u
    if len(sub.observed) != len(problem.observed):  # last fraction < 1: report the loss on everything
        result.loss = problem(result.u)
    result.evals = used
    result.history = history
    return result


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


def jacobian(problem: Problem, u: Sequence[float], h: float = 1e-2) -> np.ndarray:
    """Central-difference Jacobian of the flattened prediction w.r.t. unit-space parameters.

    The step is deliberately not tiny: contact solvers make rollouts slightly rough at
    very small scales (stick/slip switching, discrete impact times), and steps around
    1e-2 of the parameter range measure the smooth trend that matters for fitting.
    """
    u = np.clip(np.asarray(u, float), h, 1 - h)
    cols = []
    for i in range(len(u)):
        e = np.zeros_like(u)
        e[i] = h
        plus = problem.predict(problem.to_params(u + e))
        minus = problem.predict(problem.to_params(u - e))
        cols.append(((plus - minus) / (2 * h)).ravel())
    return np.stack(cols, axis=1)


def sloppiness(problem: Problem, u: Sequence[float], h: float = 1e-2) -> Sloppiness:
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


@dataclass
class Posterior:
    """Gaussian (Laplace) approximation of the parameter posterior around an estimate.

    Coordinates are "natural": log(x) for log-scaled parameters, x otherwise, so a log
    parameter's interval is multiplicative: x * exp(+-std).
    """

    mean: dict[str, float]  # estimate in physical units
    cov: np.ndarray  # covariance in natural coordinates
    noise_std: float  # per-coordinate observation noise used
    specs: list
    unidentified: list[str]  # parameters dominated by (near-)null directions

    @property
    def std(self) -> dict[str, float]:
        return {s.name: float(np.sqrt(self.cov[i, i])) for i, s in enumerate(self.specs)}

    def interval(self, name: str, k: float = 2.0) -> tuple[float, float]:
        """Approximate central interval of +-k standard deviations, in physical units."""
        i = [s.name for s in self.specs].index(name)
        s, x, sd = self.specs[i], self.mean[name], float(np.sqrt(self.cov[i, i]))
        if s.log:
            return x * float(np.exp(-k * sd)), x * float(np.exp(k * sd))
        return x - k * sd, x + k * sd

    def correlation(self) -> np.ndarray:
        d = np.sqrt(np.clip(np.diag(self.cov), 1e-300, None))
        return self.cov / np.outer(d, d)


def laplace(
    problem: Problem,
    u: Sequence[float],
    noise_std: float | None = None,
    h: float = 1e-2,
    rcond: float = 1e-3,
) -> Posterior:
    """Laplace approximation for a least-squares fit: cov = sigma^2 (J^T J)^-1.

    ``J`` is the Jacobian of the predicted trajectory w.r.t. natural coordinates and
    sigma the per-coordinate observation noise (estimated from the residuals when not
    given). Directions with eigenvalues below ``rcond * max`` are treated as not
    identified: they are reported in ``unidentified`` and given the prior width
    (the full parameter range) instead of an infinite variance. ``rcond`` is loose
    (1e-3) because finite differences with the coarse step needed for contact scenes
    turn exact symmetries into eigenvalues of ~1e-4 rather than 0.

    A clip's start (launch speed, drop height, release angle; the scene's ``start``)
    and its time offset are nuisance parameters and are profiled out before that test:
    the eigenvalues are those of the information left for the physics once the start
    has taken what it can explain (a Schur complement). A start is measured so well
    (a drop height to a fraction of a millimetre, an offset in seconds) that, left in,
    it would push a friction known to 1 % or a ball's air drag under the relative cut.
    The start's own variance comes from the full joint Gaussian.

    Caveat: on contact-rich motions (bounces) the loss is rugged at small scales, the
    optimum sits in one of many narrow wells, and these intervals are overconfident.
    """
    u = np.clip(np.asarray(u, float), h, 1 - h)
    specs = list(problem.specs)
    # d(natural)/d(u) is a constant per parameter for both linear and log scalings
    scale = np.array([np.log(s.high / s.low) if s.log else (s.high - s.low) for s in specs])
    J = jacobian(problem, u, h) / scale  # d pred / d natural
    pred = problem.predict(problem.to_params(u))
    resid = (pred - problem.observed).ravel()
    resid = resid[np.isfinite(resid)]
    if noise_std is None:
        dof = max(1, resid.size - len(specs))
        noise_std = float(np.sqrt(resid @ resid / dof))
    F = J.T @ J
    start = set(getattr(problem.scene, "start", ()))
    t = np.array([is_time_offset(s.name) or s.name.split("[")[0] in start for s in specs])
    p = ~t
    # information on the physics with the start (and time offsets) profiled out
    Ftt_inv = np.linalg.pinv(F[np.ix_(t, t)]) if t.any() else np.zeros((0, 0))
    B = -Ftt_inv @ F[np.ix_(t, p)]  # the best start moves by B dp when the physics moves by dp
    Fpp = F[np.ix_(p, p)] + F[np.ix_(p, t)] @ B
    Fpp = (Fpp + Fpp.T) / 2
    w, V = np.linalg.eigh(Fpp)
    keep = w > rcond * w.max()
    inv_w = np.where(keep, 1.0 / np.where(keep, w, 1.0), 0.0)
    cov_pp = noise_std**2 * (V * inv_w) @ V.T
    # null directions: fall back to a flat prior over the parameter range
    pspecs = [s for s, is_t in zip(specs, t) if not is_t]
    prior_var = (scale[p] / 2) ** 2  # ~ +-1 std covers the range
    unidentified = []
    for k in np.where(~keep)[0]:
        v = V[:, k]
        cov_pp += np.outer(v, v) * float(v**2 @ prior_var)
        unidentified += [pspecs[i].name for i in np.where(np.abs(v) > 0.3)[0]]
    cov = np.zeros((len(specs), len(specs)))
    cov[np.ix_(p, p)] = cov_pp
    if t.any():
        cov[np.ix_(t, p)] = B @ cov_pp
        cov[np.ix_(p, t)] = cov_pp @ B.T
        cov[np.ix_(t, t)] = noise_std**2 * Ftt_inv + B @ cov_pp @ B.T
    params = problem.to_params(u)
    return Posterior(
        mean={s.name: params[s.name] for s in specs},
        cov=cov,
        noise_std=noise_std,
        specs=specs,
        unidentified=sorted(set(unidentified)),
    )
