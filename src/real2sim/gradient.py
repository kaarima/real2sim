"""Gradient-based baselines with finite-difference derivatives (no autodiff needed).

* :func:`levenberg_marquardt`: damped Gauss-Newton on the residual vector, the
  classic tool for trajectory fitting. Each iteration costs k+1 (forward) or 2k+1
  (central) rollouts for the Jacobian.
* :func:`fd_adam`: Adam on a finite-difference gradient of the scalar loss, i.e. what
  "gradients through the simulator" would give without exploiting least-squares
  structure.

Both work in a box (the normalised [0, 1]^k space of :class:`~real2sim.identify.Problem`)
by projecting every step back into it, and count objective evaluations so they can be
compared with CMA-ES at equal simulation budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


@dataclass
class GradientResult:
    x: np.ndarray
    f: float
    evals: int
    iterations: int
    history: list[tuple[int, float]] = field(default_factory=list)  # (evals, best f)
    message: str = ""


class _Counter:
    def __init__(self, fn):
        self.fn = fn
        self.n = 0

    def __call__(self, x):
        self.n += 1
        return self.fn(x)


def fd_jacobian(residual: Callable, x: np.ndarray, r0: np.ndarray, h: float, lo, hi, central: bool) -> np.ndarray:
    """Finite-difference Jacobian of ``residual`` at ``x`` (steps flipped at the box edge)."""
    J = np.empty((r0.size, x.size))
    for i in range(x.size):
        e = np.zeros_like(x)
        if central and x[i] - h >= lo[i] and x[i] + h <= hi[i]:
            e[i] = h
            J[:, i] = (residual(x + e) - residual(x - e)) / (2 * h)
        else:
            step = h if x[i] + h <= hi[i] else -h
            e[i] = step
            J[:, i] = (residual(x + e) - r0) / step
    return J


def levenberg_marquardt(
    residual: Callable[[np.ndarray], np.ndarray],
    x0: Sequence[float],
    *,
    bounds: tuple[float, float] = (0.0, 1.0),
    h: float = 1e-2,
    central: bool = False,
    lam0: float = 1e-2,
    max_evals: int = 500,
    tol: float = 1e-12,
) -> GradientResult:
    """Minimise 0.5 * ||r(x)||^2 inside a box with Levenberg-Marquardt (Marquardt scaling)."""
    res = _Counter(lambda x: np.asarray(residual(x), float))
    x = np.clip(np.asarray(x0, float), *bounds)
    k = x.size
    lo, hi = np.full(k, bounds[0]), np.full(k, bounds[1])
    r = res(x)
    f = float(r @ r)
    lam = lam0
    history = [(res.n, f)]
    it = 0
    message = "max_evals"
    while res.n < max_evals:
        it += 1
        J = fd_jacobian(res, x, r, h, lo, hi, central)
        g = J.T @ r
        A = J.T @ J
        diag = np.maximum(np.diag(A), 1e-12)
        improved = False
        while res.n < max_evals:
            step = np.linalg.solve(A + lam * np.diag(diag), -g)
            x_new = np.clip(x + step, lo, hi)
            r_new = res(x_new)
            f_new = float(r_new @ r_new) if np.all(np.isfinite(r_new)) else np.inf
            if f_new < f:
                lam = max(lam / 3, 1e-9)
                done = f - f_new < tol * max(f, 1e-30) or np.linalg.norm(x_new - x) < 1e-9
                x, r, f = x_new, r_new, f_new
                improved = True
                history.append((res.n, f))
                break
            lam *= 4
            if lam > 1e8:
                break
        if not improved:
            message = "no improving step"
            break
        if done:
            message = "converged"
            break
    return GradientResult(x=x, f=f, evals=res.n, iterations=it, history=history, message=message)


def fd_adam(
    loss: Callable[[np.ndarray], float],
    x0: Sequence[float],
    *,
    bounds: tuple[float, float] = (0.0, 1.0),
    lr: float = 0.02,
    h: float = 1e-2,
    max_evals: int = 500,
    betas: tuple[float, float] = (0.9, 0.999),
) -> GradientResult:
    """Adam with a forward-difference gradient, projected onto the box."""
    f_ = _Counter(lambda x: float(loss(x)))
    x = np.clip(np.asarray(x0, float), *bounds)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    best_x, best_f = x.copy(), np.inf
    history = []
    t = 0
    while f_.n + x.size + 1 <= max_evals:
        t += 1
        f0 = f_(x)
        if f0 < best_f:
            best_x, best_f = x.copy(), f0
        history.append((f_.n, best_f))
        g = np.empty_like(x)
        for i in range(x.size):
            e = np.zeros_like(x)
            e[i] = h if x[i] + h <= bounds[1] else -h
            g[i] = (f_(x + e) - f0) / e[i]
        g = np.where(np.isfinite(g), g, 0.0)
        m = betas[0] * m + (1 - betas[0]) * g
        v = betas[1] * v + (1 - betas[1]) * g**2
        mhat = m / (1 - betas[0] ** t)
        vhat = v / (1 - betas[1] ** t)
        x = np.clip(x - lr * mhat / (np.sqrt(vhat) + 1e-12), *bounds)
    return GradientResult(x=best_x, f=best_f, evals=f_.n, iterations=t, history=history, message="max_evals")
