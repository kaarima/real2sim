"""Trajectory losses: how far is the simulated motion from the observed one?

All functions take trajectories as arrays of shape (N, D) (D = 2 for pixel tracks,
3 for world positions) sampled at the same frame rate unless stated otherwise.
Missing observations (lost tracks) can be passed as NaN rows and are ignored by
``position_loss`` and ``velocity_loss``.
"""

from __future__ import annotations

import numpy as np


def _as2d(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[:, None] if x.ndim == 1 else x


def _common(a, b):
    a, b = _as2d(a), _as2d(b)
    n = min(len(a), len(b))
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"dimension mismatch: {a.shape} vs {b.shape}")
    return a[:n], b[:n]


def position_loss(sim, obs) -> float:
    """Mean squared Euclidean distance between frames (over frames present in both)."""
    a, b = _common(sim, obs)
    d2 = np.sum((a - b) ** 2, axis=1)
    d2 = d2[np.isfinite(d2)]
    return float(d2.mean()) if d2.size else float("inf")


def trajectory_error(real, sim) -> float:
    """Root-mean-square distance between a real (tracked) and a simulated trajectory.

    Same units as the inputs (metres for world positions, pixels for image tracks), so
    it reads directly as "the sim is off by this much on average". Frames are matched
    by index over the shorter of the two; frames where the real track is missing (NaN)
    are skipped. Returns inf if no frame can be compared.
    """
    return float(np.sqrt(position_loss(sim, real)))


def finite_difference(x, dt) -> np.ndarray:
    """Central differences (one-sided at the ends); same length as ``x``. ``dt`` is the
    frame spacing, or an array with each frame's time for unevenly spaced frames."""
    return np.gradient(_as2d(x), dt, axis=0)


def velocity_loss(sim, obs, dt) -> float:
    """Mean squared velocity error. Sensitive to timing of impacts and stops."""
    return position_loss(finite_difference(sim, dt), finite_difference(obs, dt))


def resample(t_src, x, t_dst) -> np.ndarray:
    """Linear interpolation of a trajectory to new times (NaN outside the source range)."""
    x = _as2d(x)
    t_src, t_dst = np.asarray(t_src, float), np.asarray(t_dst, float)
    out = np.column_stack([np.interp(t_dst, t_src, x[:, k], left=np.nan, right=np.nan) for k in range(x.shape[1])])
    return out


def shifted_position_loss(sim, obs, dt: float, max_shift: float, n_shifts: int = 41) -> tuple[float, float]:
    """Position loss minimised over a constant time offset of the observation.

    A phone video rarely starts at the exact release instant. ``obs`` is assumed to be
    ``sim`` delayed by an unknown ``shift`` in [-max_shift, max_shift] seconds.
    Returns (loss, best_shift).
    """
    a, b = _as2d(sim), _as2d(obs)
    t_a = np.arange(len(a)) * dt
    t_b = np.arange(len(b)) * dt
    best = (float("inf"), 0.0)
    for s in np.linspace(-max_shift, max_shift, n_shifts):
        # observation frame k at time t_b[k] corresponds to sim time t_b[k] - s
        a_s = resample(t_a, a, t_b - s)
        loss = position_loss(a_s, b)
        if loss < best[0]:
            best = (loss, float(s))
    return best


def dtw(a, b, band: int | None = None) -> tuple[float, list[tuple[int, int]]]:
    """Dynamic time warping with squared-Euclidean local cost.

    Returns (total cost / path length, warping path). ``band`` is an optional
    Sakoe-Chiba radius (in frames) around the rescaled diagonal.
    """
    a, b = _as2d(a), _as2d(b)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("empty trajectory")
    cost = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
    if band is not None:
        i = np.arange(n)[:, None] * (m - 1) / max(n - 1, 1)
        j = np.arange(m)[None, :]
        cost = np.where(np.abs(j - i) <= band, cost, np.inf)

    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        row_prev = D[i - 1]
        # vertical / diagonal moves are known for the whole row at once ...
        best_vd = np.minimum(row_prev[1:], row_prev[:-1]) + cost[i - 1]
        row = D[i]
        # ... the horizontal move is a running recursion along the row
        acc = np.inf
        for j in range(m):
            acc = min(best_vd[j], acc + cost[i - 1, j])
            row[j + 1] = acc

    # backtrack
    path = [(n - 1, m - 1)]
    i, j = n, m
    while (i, j) != (1, 1):
        candidates = []
        if i > 1 and j > 1:
            candidates.append((D[i - 1, j - 1], i - 1, j - 1))
        if i > 1:
            candidates.append((D[i - 1, j], i - 1, j))
        if j > 1:
            candidates.append((D[i, j - 1], i, j - 1))
        _, i, j = min(candidates)
        path.append((i - 1, j - 1))
    path.reverse()
    total = D[n, m]
    return float(total / len(path)), path


def dtw_loss(sim, obs, band: int | None = None) -> float:
    """DTW cost normalised by path length (comparable to ``position_loss``)."""
    return dtw(sim, obs, band)[0]


LOSSES = {
    "position": lambda sim, obs, dt: position_loss(sim, obs),
    "velocity": lambda sim, obs, dt: velocity_loss(sim, obs, dt),
    "pos+vel": lambda sim, obs, dt: position_loss(sim, obs) + 0.01 * velocity_loss(sim, obs, dt),
    "dtw": lambda sim, obs, dt: dtw_loss(sim, obs, band=max(5, len(obs) // 10)),
}
