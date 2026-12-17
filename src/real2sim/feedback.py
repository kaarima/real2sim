"""A policy with feedback: push a block onto a mark in several pushes.

The one-action tasks in :mod:`real2sim.policy` are open loop: the policy picks one push
and never sees what happened. Here the block must end on a mark ``mark`` metres away
and the robot gets ``pushes`` pushes. Before each push it sees where the block is (the
state), so a push that fell short can be made up by the next one.

The controller is built on the same simulated tries as before (an
:class:`~real2sim.policy.InversePolicy` learned in a training simulator):

* split the remaining distance evenly over the pushes left and ask the inverse policy
  for the push speed that slides that far in the training simulator;
* run it in the real world (whose push speed has some execution noise), look where the
  block stopped, repeat.

With ``adapt=True`` it also learns from the pushes it has made. On a flat floor a push's
slide is ``v^2 / (2 mu g)``, so a wrong friction scales every slide by the same factor:
``real(v) = c * sim(v)``. After each push the controller estimates ``c`` (geometric mean
of achieved / planned) and plans the next one in the simulator for ``remaining / c``.
That is calibration again, one observation at a time, inside the episode.

A block cannot be pulled back: a push that overshoots the mark ends the episode. So
the first pushes should stop short on purpose (``reserve``), by as much as the slide is
uncertain: the execution noise, and what the training simulator doesn't know about the
physics (:func:`slide_spread` over a calibration's posterior samples, :func:`reserve_for`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

import numpy as np

from .policy import PUSH, InversePolicy, Task

# PUSH asks for one slide in 0.15-0.8 m. Several pushes need short slides too (the last
# correction can be a few centimetres) and long ones (a whole mark in one push).
PUSH_ANY = replace(PUSH, targets=(0.02, 1.2))

MIN_PUSH = 0.005  # m: closer than this to the mark, the robot doesn't push again


@dataclass
class Episode:
    """One try at the mark: positions after each push (starting at 0) and push speeds."""

    mark: float
    positions: list[float] = field(default_factory=lambda: [0.0])
    actions: list[float] = field(default_factory=list)
    scale: list[float] = field(default_factory=list)  # estimate of c before each push

    @property
    def error(self) -> float:
        """Signed final error, m (positive: past the mark)."""
        return self.positions[-1] - self.mark

    def overshot(self, tol: float = 0.01) -> bool:
        """Ended more than ``tol`` past the mark (nothing can bring it back)."""
        return self.error > tol


@dataclass
class FeedbackController:
    """Closed-loop pushes from an inverse policy learned in a training simulator."""

    policy: InversePolicy
    pushes: int = 2
    adapt: bool = False
    reserve: float | None = None
    sim: Sequence[Mapping[str, float]] | None = None  # training worlds, for adapt
    task: Task = field(default_factory=lambda: PUSH_ANY)

    def plan(self, remaining: float, pushes_left: int, scale: float = 1.0) -> tuple[float, float]:
        """Distance to aim this push at (real world) and the push speed for it.

        By default the remaining distance is split evenly over the pushes left. With
        ``reserve`` every push but the last aims at ``(1 - reserve) * remaining``: it
        stops short on purpose, so an error of a few percent cannot carry it past the
        mark, and the last push is a short (precise) correction.
        """
        if pushes_left == 1:
            aim = remaining
        elif self.reserve is None:
            aim = remaining / pushes_left
        else:
            aim = (1.0 - self.reserve) * remaining
        return aim, float(self.policy(aim / scale))

    def predict(self, action: float) -> float:
        """Slide the training simulator predicts for ``action`` (mean over ``sim``).

        The robot knows the push it asked for, not what its motor did, so the real slide
        is compared with the simulated slide of the *commanded* speed. Without ``sim``
        the plan's own target (``aim / scale``) stands in for it, which also counts the
        inverse policy's fit error as a physics error.
        """
        return float(np.mean([self.task.run(w, action) for w in self.sim]))

    def run(
        self,
        world: Mapping[str, float],
        mark: float,
        noise: float = 0.0,
        rng: np.random.Generator | int | None = None,
    ) -> Episode:
        """Push the block toward ``mark`` in ``world``. ``noise`` is the relative standard
        deviation of the executed push speed (a real robot never pushes exactly as asked)."""
        rng = np.random.default_rng(rng)
        ep = Episode(mark=mark)
        log_ratios: list[float] = []
        lo, hi = self.task.action_range
        for k in range(self.pushes, 0, -1):
            remaining = mark - ep.positions[-1]
            if remaining < MIN_PUSH:  # on the mark, or already past it
                break
            scale = float(np.exp(np.mean(log_ratios))) if log_ratios else 1.0
            aim, v = self.plan(remaining, k, scale)
            executed = float(np.clip(v * (1.0 + noise * rng.standard_normal()), lo, hi))
            slide = self.task.run(world, executed)
            ep.actions.append(v)
            ep.scale.append(scale)
            ep.positions.append(ep.positions[-1] + slide)
            if self.adapt and slide > 0:
                predicted = self.predict(v) if self.sim else aim / scale
                if predicted > 0:
                    log_ratios.append(float(np.log(slide / predicted)))
        return ep


def reserve_for(rel_std: float, z: float = 2.0) -> float:
    """The ``reserve`` that keeps a push ``z`` sigma short of the mark when its slide is
    off by a relative ``rel_std``: aim at ``R / (1 + z rel_std)``."""
    zs = z * max(rel_std, 0.0)
    return zs / (1.0 + zs)


def slide_spread(task: Task, worlds: Sequence[Mapping[str, float]], action: float, noise: float = 0.0) -> float:
    """Relative standard deviation of one push's slide: over the training ``worlds``
    (what the simulator doesn't know about the physics) and over execution ``noise``
    (relative std of the push speed; the slide goes with v^2, so twice that)."""
    slides = np.array([task.run(w, action) for w in worlds])
    model = float(np.std(slides) / np.mean(slides)) if len(slides) > 1 else 0.0
    return float(np.hypot(model, 2.0 * noise))


def evaluate_feedback(
    controller: FeedbackController,
    world: Mapping[str, float],
    marks: Sequence[float],
    noise: float = 0.0,
    rng: np.random.Generator | int | None = None,
) -> list[Episode]:
    """One episode per mark in ``world``."""
    rng = np.random.default_rng(rng)
    return [controller.run(world, m, noise, rng) for m in marks]
