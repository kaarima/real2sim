"""A first robot-learning use of the calibrated simulator: goal-reaching with one action.

Each :class:`Task` asks for one action (how hard to push a block, from what height to
drop a ball) that reaches a target outcome (slide distance, height of the first bounce).
The policy maps the target to the action. It is learned purely in simulation, the way
goal-conditioned supervised learning ("hindsight relabelling") does it: try random
actions in the simulator, record what each one achieved, and regress the action on the
outcome. No model of the physics is written into the policy; whatever world the
simulator shows during training is what the policy learns.

Train it in different simulators (default parameters, calibrated, randomized) and run
it in the "real" world: the gap is what calibration buys.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

from .scenes import Scene, Trajectory, get_scene


def slide_distance(traj: Trajectory) -> float:
    """How far the tracked point moved along x by the end of the rollout."""
    return float(traj.pos[-1, 0] - traj.pos[0, 0])


def first_bounce_apex(traj: Trajectory) -> float:
    """Height of the tracked point at the top of the first bounce (NaN if no bounce)."""
    z = traj.pos[:, 2]
    v = np.diff(z)
    down = np.where(v < 0)[0]
    if len(down) == 0:
        return float("nan")
    up = np.where(v[down[0] :] > 0)[0]  # first frame moving up again: after the impact
    if len(up) == 0:
        return float("nan")
    after = down[0] + up[0]
    rest = v[after:]
    top = np.where(rest <= 0)[0]
    if len(top) == 0:
        return float("nan")
    i = after + top[0]
    return float(z[i])


@dataclass
class Task:
    """Pick ``action`` (a scene parameter) so that ``outcome(rollout)`` equals the target."""

    scene_name: str
    action: str
    outcome: Callable[[Trajectory], float]
    targets: tuple[float, float]  # range of targets the policy is asked for
    duration: float
    fps: float = 60.0
    fixed: dict[str, float] = field(default_factory=dict)  # task setup, not physics

    @property
    def scene(self) -> Scene:
        return get_scene(self.scene_name)

    @property
    def action_range(self) -> tuple[float, float]:
        s = self.scene.spec(self.action)
        return s.low, s.high

    def run(self, world: Mapping[str, float], action: float) -> float:
        """Outcome of ``action`` in the world with physics ``world`` (the task's own
        setup and the action override anything ``world`` says about the start)."""
        p = {**world, **self.fixed, self.action: float(action)}
        return self.outcome(self.scene.rollout(p, duration=self.duration, fps=self.fps))


PUSH = Task(
    "sliding_block",
    action="initial_velocity",
    outcome=slide_distance,
    targets=(0.15, 0.8),
    duration=2.5,
    fps=20.0,
)

BOUNCE = Task(
    "bouncing_ball",
    action="drop_height",
    outcome=first_bounce_apex,
    targets=(0.15, 0.35),
    duration=1.4,
    fps=240.0,
    fixed={"lateral_velocity": 0.0},
)

TASKS = {"push": PUSH, "bounce": BOUNCE}


def features(y: np.ndarray) -> np.ndarray:
    """[1, sqrt(y), y, y^2]: enough to describe v = sqrt(2 mu g d) or h ~ y / e^2 with
    drag, without telling the policy which one it is."""
    y = np.clip(np.asarray(y, float), 0.0, None)
    return np.stack([np.ones_like(y), np.sqrt(y), y, y**2], axis=-1)


@dataclass
class InversePolicy:
    """target -> action, a linear model on :func:`features`, clipped to the action range."""

    coef: np.ndarray
    low: float
    high: float

    def __call__(self, target: float | np.ndarray) -> np.ndarray:
        return np.clip(features(target) @ self.coef, self.low, self.high)

    @classmethod
    def fit(cls, outcomes: np.ndarray, actions: np.ndarray, low: float, high: float, ridge: float = 1e-6) -> "InversePolicy":
        """Least squares of action on outcome features (ridge keeps it well posed)."""
        ok = np.isfinite(outcomes)
        X = features(outcomes[ok])
        A = X.T @ X + ridge * np.eye(X.shape[1])
        coef = np.linalg.solve(A, X.T @ actions[ok])
        return cls(coef=coef, low=low, high=high)


def collect(
    task: Task, worlds: Sequence[Mapping[str, float]], n: int, rng: np.random.Generator | int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """``n`` random actions, each tried in the next world of ``worlds`` (cycled).

    Only actions whose outcome lands near the target range are useful for the
    regression; the rest are kept anyway (the policy fit is cheap) but never
    extrapolated to, because targets are inside the range.
    """
    rng = np.random.default_rng(rng)
    lo, hi = task.action_range
    actions = rng.uniform(lo, hi, size=n)
    outcomes = np.array([task.run(worlds[i % len(worlds)], a) for i, a in enumerate(actions)])
    return actions, outcomes


def train(
    task: Task, worlds: Sequence[Mapping[str, float]], n: int = 300, rng: np.random.Generator | int | None = None, margin: float = 0.5
) -> InversePolicy:
    """Learn a policy from ``n`` simulated tries spread over ``worlds``.

    Tries whose outcome falls far outside the target range (more than ``margin`` times
    its width beyond either end) are dropped: they say nothing about the targets and
    would bend the fit.
    """
    actions, outcomes = collect(task, worlds, n, rng)
    t0, t1 = task.targets
    pad = margin * (t1 - t0)
    keep = np.isfinite(outcomes) & (outcomes > t0 - pad) & (outcomes < t1 + pad)
    if keep.sum() < 8:
        raise RuntimeError(f"only {keep.sum()} of {n} tries reached the target range")
    return InversePolicy.fit(outcomes[keep], actions[keep], *task.action_range)


def evaluate(task: Task, policy: InversePolicy, world: Mapping[str, float], targets: Sequence[float]) -> np.ndarray:
    """Signed error (outcome - target) of the policy in ``world`` for each target."""
    targets = np.asarray(targets, float)
    return np.array([task.run(world, a) for a in policy(targets)]) - targets
