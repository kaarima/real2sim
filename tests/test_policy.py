import numpy as np
import pytest

from real2sim.policy import PUSH, InversePolicy, evaluate, first_bounce_apex, slide_distance, train
from real2sim.scenes import Trajectory


def _traj(z, x=None):
    z = np.asarray(z, float)
    x = np.zeros_like(z) if x is None else np.asarray(x, float)
    pos = np.stack([x, np.zeros_like(z), z], axis=1)
    return Trajectory(t=np.arange(len(z)) / 100.0, pos=pos, qpos=pos)


def test_first_bounce_apex_is_the_top_after_the_first_impact():
    t = np.linspace(0, 1, 201)
    fall = 1.0 - 4.9 * t[:46] ** 2  # down to ~0
    up = fall[-1] + 3.0 * t[1:80] - 4.9 * t[1:80] ** 2  # leaves at 3 m/s: apex ~ 0.46 m above
    z = np.concatenate([fall, up])
    apex = first_bounce_apex(_traj(z))
    assert apex == pytest.approx(fall[-1] + 3.0**2 / (2 * 9.8), abs=0.01)
    assert np.isnan(first_bounce_apex(_traj(np.linspace(1, 0, 50))))  # never bounces


def test_slide_distance():
    assert slide_distance(_traj(np.zeros(5), x=[0.1, 0.3, 0.5, 0.6, 0.6])) == pytest.approx(0.5)


def test_inverse_policy_learns_the_coulomb_law_from_tries():
    """Tries v -> d = v^2 / (2 mu g): the regression on outcome features gives back v(d)."""
    mu, g = 0.4, 9.81
    v = np.random.default_rng(0).uniform(0.5, 4.0, 200)
    d = v**2 / (2 * mu * g)
    pol = InversePolicy.fit(d, v, 0.5, 4.0)
    targets = np.array([0.2, 0.5, 1.0])
    assert pol(targets) == pytest.approx(np.sqrt(2 * mu * g * targets), rel=1e-3)
    assert pol(np.array([100.0]))[0] == 4.0  # clipped to the action range


def test_policy_trained_in_the_right_world_reaches_its_targets():
    real = {"friction": 0.55}
    targets = np.linspace(*PUSH.targets, 4)
    err = evaluate(PUSH, train(PUSH, [real], n=60, rng=0), real, targets)
    assert np.abs(err).max() < 0.01


def test_policy_trained_with_too_little_friction_falls_short():
    """Trained on the default friction (0.3) and run on a block with 0.55: every push is
    too gentle, by more the farther the target."""
    targets = np.linspace(*PUSH.targets, 4)
    err = evaluate(PUSH, train(PUSH, [{"friction": 0.3}], n=60, rng=0), {"friction": 0.55}, targets)
    assert np.all(err < -0.05)
    assert np.all(np.diff(err) < 0)


def test_policy_trained_on_several_worlds_lands_between_them():
    targets = np.array([0.5])
    real = {"friction": 0.55}
    lo = evaluate(PUSH, train(PUSH, [{"friction": 0.45}], n=60, rng=0), real, targets)[0]
    hi = evaluate(PUSH, train(PUSH, [{"friction": 0.7}], n=60, rng=0), real, targets)[0]
    mix = evaluate(PUSH, train(PUSH, [{"friction": 0.45}, {"friction": 0.7}], n=120, rng=0), real, targets)[0]
    assert lo < mix < hi
