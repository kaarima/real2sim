import numpy as np
import pytest

from real2sim.feedback import (
    PUSH_ANY,
    Episode,
    FeedbackController,
    evaluate_feedback,
    reserve_for,
    slide_spread,
)
from real2sim.policy import train

REAL = {"friction": 0.55}
MARKS = np.linspace(0.3, 1.0, 5)


@pytest.fixture(scope="module")
def policies():
    """Inverse policies learned in the right simulator and in the default one (0.3)."""
    return {
        "true": train(PUSH_ANY, [REAL], n=80, rng=0),
        "default": train(PUSH_ANY, [{"friction": 0.3}], n=80, rng=0),
        "high": train(PUSH_ANY, [{"friction": 0.8}], n=80, rng=0),
    }


def _errors(controller, world=REAL, **kw):
    return np.array([ep.error for ep in evaluate_feedback(controller, world, MARKS, **kw)])


def test_episode_error_and_overshoot():
    ep = Episode(mark=0.5, positions=[0.0, 0.3, 0.52])
    assert ep.error == pytest.approx(0.02)
    assert ep.overshot() and not ep.overshot(tol=0.05)


def test_two_pushes_in_the_right_simulator_land_on_the_mark(policies):
    ctrl = FeedbackController(policies["true"], pushes=2)
    eps = evaluate_feedback(ctrl, REAL, MARKS)
    assert all(len(ep.actions) == 2 for ep in eps)
    assert np.abs([ep.error for ep in eps]).max() < 0.01
    assert all(0 < ep.positions[1] < ep.mark for ep in eps)  # first push ~ half way


def test_feedback_makes_up_part_of_a_wrong_simulator(policies):
    """Trained with friction 0.3 on a block with 0.55, every push covers only ~55 % of
    what it plans. One push misses by ~45 % of the mark; a second push, planned from
    where the block stopped, makes up part of that."""
    one = _errors(FeedbackController(policies["default"], pushes=1))
    two = _errors(FeedbackController(policies["default"], pushes=2))
    assert np.all(one < 0) and np.all(two < 0)  # always short
    assert np.all(np.abs(two) < 0.8 * np.abs(one))


def test_adapting_to_the_first_push_removes_the_friction_error(policies):
    """real(v) = c * sim(v) on a flat floor: one push measures c, the second is right."""
    ctrl = FeedbackController(policies["default"], pushes=2, adapt=True)
    eps = evaluate_feedback(ctrl, REAL, MARKS)
    assert np.abs([ep.error for ep in eps]).max() < 0.01
    assert eps[0].scale[0] == 1.0
    assert eps[0].scale[1] == pytest.approx(0.3 / 0.55, rel=0.05)  # the measured c


def test_a_push_past_the_mark_ends_the_episode(policies):
    """Trained with friction 0.8 the first push slides ~45 % too far: an even split
    overshoots on the very first push and the robot does not push again."""
    eps = evaluate_feedback(FeedbackController(policies["high"], pushes=2), REAL, [0.4])
    assert eps[0].positions[1] < 0.4  # half way planned, ~0.29 m real
    eps = evaluate_feedback(FeedbackController(policies["high"], pushes=2, reserve=0.0), REAL, [0.4])
    assert eps[0].overshot() and len(eps[0].actions) == 1


def test_reserve_keeps_the_first_push_short_of_the_mark(policies):
    """With 3 % speed noise (6 % on the slide) a 2-sigma reserve keeps every first push
    short, and the short last push is more precise than an even split."""
    rel = slide_spread(PUSH_ANY, [REAL], 2.0, noise=0.03)
    assert rel == pytest.approx(0.06)
    r = reserve_for(rel)
    assert r == pytest.approx(0.12 / 1.12)
    marks = np.linspace(0.3, 1.0, 12)
    even = evaluate_feedback(FeedbackController(policies["true"], pushes=2), REAL, marks, noise=0.03, rng=0)
    kept = evaluate_feedback(FeedbackController(policies["true"], pushes=2, reserve=r), REAL, marks, noise=0.03, rng=0)
    assert all(ep.positions[1] < ep.mark for ep in kept)
    assert np.mean(np.abs([e.error for e in kept])) < np.mean(np.abs([e.error for e in even]))


def test_slide_spread_sees_the_friction_uncertainty():
    worlds = [{"friction": f} for f in (0.5, 0.55, 0.6)]
    rel = slide_spread(PUSH_ANY, worlds, 2.0)
    # slide ~ 1/mu: relative spread ~ std(1/mu) / mean(1/mu) ~ 7.5 %
    inv = 1 / np.array([0.5, 0.55, 0.6])
    assert rel == pytest.approx(np.std(inv) / np.mean(inv), rel=0.1)
    assert reserve_for(0.0) == 0.0


def test_adapt_compares_with_the_simulated_slide_of_the_commanded_push(policies):
    """With its training worlds the controller predicts each push's slide by simulating
    the commanded speed, so the measured ratio is the friction ratio itself."""
    ctrl = FeedbackController(policies["default"], pushes=2, adapt=True, sim=[{"friction": 0.3}])
    ep = ctrl.run(REAL, 0.8)
    assert ctrl.predict(ep.actions[0]) == pytest.approx(PUSH_ANY.run({"friction": 0.3}, ep.actions[0]))
    assert ep.scale[1] == pytest.approx(0.3 / 0.55, rel=0.02)
    assert abs(ep.error) < 0.005
