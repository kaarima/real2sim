"""CMA-ES (Covariance Matrix Adaptation Evolution Strategy), written from scratch.

Follows N. Hansen, "The CMA Evolution Strategy: A Tutorial" (arXiv:1604.00772),
with weighted recombination, cumulative step-size adaptation and rank-one + rank-mu
covariance updates. Box constraints are handled by evaluating the projection of each
candidate onto the box and adding a quadratic penalty on the distance to it, which
keeps the distribution unbiased inside the box.

Usage::

    es = CMAES(x0, sigma0=0.3, bounds=(0, 1), seed=0)
    while not es.stop():
        X = es.ask()
        es.tell(X, [f(x) for x in X])
    es.best_x, es.best_f
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


class CMAES:
    def __init__(
        self,
        x0: Sequence[float],
        sigma0: float,
        popsize: int | None = None,
        bounds: tuple[float | np.ndarray, float | np.ndarray] | None = None,
        seed: int | None = None,
        tol_f: float = 1e-12,
        tol_x: float = 1e-12,
        max_evals: int | None = None,
    ):
        self.mean = np.array(x0, dtype=float)
        n = self.n = len(self.mean)
        if n < 1:
            raise ValueError("need at least one dimension")
        self.sigma = float(sigma0)
        self.rng = np.random.default_rng(seed)
        self.bounds = None
        if bounds is not None:
            lo = np.broadcast_to(np.asarray(bounds[0], float), (n,)).copy()
            hi = np.broadcast_to(np.asarray(bounds[1], float), (n,)).copy()
            if np.any(lo >= hi):
                raise ValueError("lower bounds must be below upper bounds")
            self.bounds = (lo, hi)
            self.mean = np.clip(self.mean, lo, hi)

        # --- selection and recombination
        self.lam = popsize or 4 + int(3 * math.log(n))
        self.mu = self.lam // 2
        w = math.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = w / w.sum()
        self.mueff = 1.0 / np.sum(self.weights**2)

        # --- adaptation constants
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))

        # --- dynamic state
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.B = np.eye(n)
        self.D = np.ones(n)
        self.C = np.eye(n)
        self.invsqrtC = np.eye(n)
        self.eigen_eval = 0
        self.generation = 0
        self.evals = 0
        self.best_x = self.mean.copy()
        self.best_f = math.inf
        self.tol_f, self.tol_x = tol_f, tol_x
        self.max_evals = max_evals if max_evals is not None else 1000 * n**2
        self._last_fs: list[float] = []
        self._pending: np.ndarray | None = None

    # ------------------------------------------------------------------------------
    def ask(self) -> np.ndarray:
        """Sample ``popsize`` candidates (rows). Returned points may lie outside the box."""
        z = self.rng.standard_normal((self.lam, self.n))
        y = (z * self.D) @ self.B.T  # ~ N(0, C)
        X = self.mean + self.sigma * y
        self._pending = X
        return X.copy()

    def repair(self, x: np.ndarray) -> np.ndarray:
        """Project onto the box (identity without bounds)."""
        if self.bounds is None:
            return x
        return np.clip(x, *self.bounds)

    def penalized(self, X: np.ndarray, fs: Sequence[float]) -> np.ndarray:
        """Fitness used for ranking: f(repair(x)) + w * ||x - repair(x)||^2 / sigma^2.

        The weight scales with the typical objective value so the penalty matters
        without dominating; dividing by sigma^2 makes it bite harder as the search
        distribution contracts towards a boundary.
        """
        fs = np.asarray(fs, float)
        if self.bounds is None:
            return fs
        dist2 = np.sum((X - self.repair(X)) ** 2, axis=1)
        finite = fs[np.isfinite(fs)]
        w = max(1e-12, float(np.median(np.abs(finite)))) if finite.size else 1.0
        return fs + w * dist2 / self.sigma**2

    def tell(self, X: np.ndarray, fs: Sequence[float]) -> None:
        """Update from the candidates returned by ``ask`` and their objective values.

        ``fs`` must be the objective at ``repair(X)`` (``minimize`` does this for you).
        """
        X = np.asarray(X, float)
        fs = np.asarray(fs, float)
        if X.shape != (self.lam, self.n) or fs.shape != (self.lam,):
            raise ValueError("tell() expects the full population from ask()")
        fs = np.where(np.isfinite(fs), fs, np.inf)
        self.evals += self.lam
        self.generation += 1

        i_best = int(np.argmin(fs))
        if fs[i_best] < self.best_f:
            self.best_f = float(fs[i_best])
            self.best_x = self.repair(X[i_best]).copy()
        self._last_fs = list(np.sort(fs))

        rank_f = self.penalized(X, fs)  # non-finite values were mapped to +inf: ranked last
        order = np.argsort(rank_f)[: self.mu]
        old_mean = self.mean
        self.mean = self.weights @ X[order]

        # step-size path and sigma
        y_mean = (self.mean - old_mean) / self.sigma
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (self.invsqrtC @ y_mean)
        ps_norm = np.linalg.norm(self.ps)
        hsig = ps_norm / math.sqrt(1 - (1 - self.cs) ** (2 * self.generation)) / self.chi_n < 1.4 + 2 / (self.n + 1)

        # covariance paths and matrix
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y_mean
        Y = (X[order] - old_mean) / self.sigma
        rank_mu = (Y.T * self.weights) @ Y
        delta_h = (1 - hsig) * self.cc * (2 - self.cc)
        self.C = (
            (1 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + delta_h * self.C)
            + self.cmu * rank_mu
        )
        self.sigma *= math.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1))

        # eigendecomposition, lazily (O(n^3) every ~n/10 generations)
        if self.evals - self.eigen_eval > self.lam / (self.c1 + self.cmu) / self.n / 10:
            self.eigen_eval = self.evals
            self.C = np.triu(self.C) + np.triu(self.C, 1).T
            d2, self.B = np.linalg.eigh(self.C)
            self.D = np.sqrt(np.maximum(d2, 1e-300))
            self.invsqrtC = (self.B / self.D) @ self.B.T

    # ------------------------------------------------------------------------------
    def stop(self) -> dict[str, float]:
        """Non-empty dict of triggered termination criteria."""
        out: dict[str, float] = {}
        if self.evals >= self.max_evals:
            out["max_evals"] = self.evals
        if self.generation > 1 and len(self._last_fs) > 1:
            if self._last_fs[-1] - self._last_fs[0] < self.tol_f and self.sigma * self.D.max() < 1e3 * self.tol_x:
                out["tol_f"] = self._last_fs[-1] - self._last_fs[0]
        if self.sigma * self.D.max() < self.tol_x:
            out["tol_x"] = self.sigma * self.D.max()
        if self.D.max() > 1e7 * self.D.min():
            out["condition"] = (self.D.max() / self.D.min()) ** 2
        return out

    @property
    def stds(self) -> np.ndarray:
        """Current per-coordinate standard deviations of the search distribution."""
        return self.sigma * np.sqrt(np.diag(self.C))


@dataclass
class OptimizeResult:
    x: np.ndarray
    f: float
    evals: int
    generations: int
    stop: dict
    history: list[tuple[int, float]] = field(default_factory=list)  # (evals, best f so far)
    cov: np.ndarray | None = None  # final sigma^2 * C
    mean: np.ndarray | None = None


def minimize(
    f: Callable[[np.ndarray], float],
    x0: Sequence[float],
    sigma0: float,
    *,
    bounds=None,
    popsize: int | None = None,
    seed: int | None = None,
    max_evals: int | None = None,
    tol_f: float = 1e-12,
    tol_x: float = 1e-12,
    target_f: float | None = None,
    callback: Callable[[CMAES], None] | None = None,
) -> OptimizeResult:
    """Minimise ``f`` with CMA-ES. ``f`` is only ever called inside ``bounds``."""
    es = CMAES(x0, sigma0, popsize=popsize, bounds=bounds, seed=seed, max_evals=max_evals, tol_f=tol_f, tol_x=tol_x)
    history = []
    stop: dict = {}
    while not stop:
        X = es.ask()
        fs = [f(es.repair(x)) for x in X]
        es.tell(X, fs)
        history.append((es.evals, es.best_f))
        if callback is not None:
            callback(es)
        stop = es.stop()
        if target_f is not None and es.best_f <= target_f:
            stop = {"target_f": es.best_f}
    return OptimizeResult(
        x=es.best_x,
        f=es.best_f,
        evals=es.evals,
        generations=es.generation,
        stop=stop,
        history=history,
        cov=es.sigma**2 * es.C,
        mean=es.mean.copy(),
    )
