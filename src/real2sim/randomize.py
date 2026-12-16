"""Domain randomization ranges from a calibration's uncertainty.

Domain randomization trains a policy on many simulators at once so that the real world
looks like just one more sample. The usual ranges are guessed ("friction 0.2 to 1.0"):
too narrow and the real world falls outside them, too wide and the policy becomes timid
because it must work for objects that don't exist. A calibration gives a better answer:
sample the physics from its posterior (:class:`~real2sim.identify.Posterior`).

Samples are drawn from the Laplace Gaussian in natural coordinates (log for scale
parameters), so correlations are kept: when the video only pins down a combination
(a pendulum's damping and dry friction trade off on one swing) the samples move along
that combination instead of filling a box that also covers motions the video rules out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from .identify import Posterior, is_time_offset
from .scenes import ParamSpec, Scene


def _natural(spec: ParamSpec, x: float) -> float:
    return float(np.log(x)) if spec.log else float(x)


def _physical(spec: ParamSpec, z: float) -> float:
    return float(np.exp(z)) if spec.log else float(z)


def _bounds(spec: ParamSpec) -> tuple[float, float]:
    return _natural(spec, spec.low), _natural(spec, spec.high)


@dataclass
class Randomization:
    """A distribution over physics parameters, in natural coordinates.

    ``mean`` and ``cov`` are over ``specs`` (log for log parameters). ``fixed`` holds
    parameters every sample shares (known masses, a clip's launch speed). Samples are
    truncated to ``k`` standard deviations per parameter and to the parameter's range.
    """

    specs: list[ParamSpec]
    mean: np.ndarray
    cov: np.ndarray
    k: float = 2.0
    fixed: dict[str, float] = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.specs]

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.cov), 0.0, None))

    def _limits(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([_bounds(s)[0] for s in self.specs])
        hi = np.array([_bounds(s)[1] for s in self.specs])
        return np.maximum(self.mean - self.k * self.std, lo), np.minimum(self.mean + self.k * self.std, hi)

    def ranges(self) -> dict[str, tuple[float, float]]:
        """Per-parameter range (physical units) that samples stay in."""
        lo, hi = self._limits()
        return {s.name: (_physical(s, a), _physical(s, b)) for s, a, b in zip(self.specs, lo, hi)}

    def sample(self, n: int, rng: np.random.Generator | int | None = None) -> list[dict[str, float]]:
        """``n`` parameter dicts from the (truncated) Gaussian, correlations kept."""
        rng = np.random.default_rng(rng)
        w, V = np.linalg.eigh(self.cov)
        L = V * np.sqrt(np.clip(w, 0.0, None))
        lo, hi = self._limits()
        out: list[np.ndarray] = []
        for _ in range(1000):  # rejection keeps the shape of the Gaussian inside the box
            if len(out) >= n:
                break
            z = self.mean + rng.standard_normal((2 * (n - len(out)) + 8, len(self.specs))) @ L.T
            out += [row for row in z if np.all(row >= lo) and np.all(row <= hi)]
        else:
            raise RuntimeError("almost no samples fall inside the ranges; is the mean outside the parameter range?")
        return [self._to_params(row) for row in out[:n]]

    def uniform(self, n: int, rng: np.random.Generator | int | None = None) -> list[dict[str, float]]:
        """``n`` samples uniform in :meth:`ranges` (log-uniform for log parameters),
        independently per parameter: the box most domain randomization code uses."""
        rng = np.random.default_rng(rng)
        lo, hi = self._limits()
        return [self._to_params(row) for row in rng.uniform(lo, hi, size=(n, len(self.specs)))]

    def _to_params(self, z: np.ndarray) -> dict[str, float]:
        p = dict(self.fixed)
        p.update({s.name: _physical(s, float(v)) for s, v in zip(self.specs, z)})
        return p

    def contains(self, params: Mapping[str, float]) -> bool:
        """Whether ``params`` lies inside :meth:`ranges` for every randomized parameter."""
        return all(lo <= params[n] <= hi for n, (lo, hi) in self.ranges().items())

    # -- constructors ---------------------------------------------------------------
    @classmethod
    def from_posterior(
        cls,
        posterior: Posterior,
        scene: Scene | None = None,
        names: Sequence[str] | None = None,
        k: float = 2.0,
        inflate: float = 1.0,
        min_rel: float = 0.0,
    ) -> "Randomization":
        """Randomize the physics of a calibration.

        ``names`` defaults to the posterior's parameters that are physics: not a
        ``time_offset``, not a per-clip parameter (``name[i]``) and, with ``scene``,
        not one of the scene's start parameters. The others stay at their estimate
        in ``fixed``.

        ``inflate`` scales the standard deviations (Laplace intervals are overconfident
        on contact-rich motions, and the simulator itself is not exact); ``min_rel``
        is a floor on each standard deviation, as a relative change (0.05 = +-5 %
        per sigma), so a parameter the video pins down very tightly still gets some
        spread for the effects the simulator doesn't model.
        """
        all_names = [s.name for s in posterior.specs]
        if names is None:
            start = set(scene.start) if scene is not None else set()
            names = [n for n in all_names if not is_time_offset(n) and "[" not in n and n not in start]
        idx = [all_names.index(n) for n in names]
        specs = [posterior.specs[i] for i in idx]
        mean = np.array([_natural(s, posterior.mean[s.name]) for s in specs])
        cov = posterior.cov[np.ix_(idx, idx)] * inflate**2
        if min_rel > 0:
            floor = np.array([np.log1p(min_rel) if s.log else min_rel * abs(m) for s, m in zip(specs, mean)])
            d = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
            scale = np.maximum(d, floor) / d
            cov = cov * np.outer(scale, scale)  # widen, keep the correlations
        fixed = {n: v for n, v in posterior.mean.items() if n not in names and not is_time_offset(n) and "[" not in n}
        return cls(specs=specs, mean=mean, cov=cov, k=k, fixed=fixed)

    @classmethod
    def prior(cls, scene: Scene, names: Sequence[str], fixed: Mapping[str, float] | None = None) -> "Randomization":
        """The uncalibrated choice: each parameter anywhere in its range (uniform in
        natural coordinates; use :meth:`uniform` to sample it)."""
        specs = [scene.spec(n) for n in names]
        lo = np.array([_bounds(s)[0] for s in specs])
        hi = np.array([_bounds(s)[1] for s in specs])
        mean = (lo + hi) / 2
        std = (hi - lo) / 2
        return cls(specs=specs, mean=mean, cov=np.diag(std**2), k=1.0, fixed=dict(fixed or {}))
