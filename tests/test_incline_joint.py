"""The incline-angle bias used in experiments/incline_joint.py matches the simulator."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from real2sim.identify import Problem
from real2sim.scenes import get_scene

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("incline_joint", ROOT / "experiments" / "incline_joint.py")
incline_joint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(incline_joint)


def test_bias_is_zero_when_the_angle_is_right():
    assert incline_joint.friction_bias(0.3, 6.0, 6.0) == pytest.approx(0.3)
    assert incline_joint.friction_bias(0.3, 0.0, 0.0) == pytest.approx(0.3)


@pytest.mark.parametrize("true_deg, used_deg", [(6.0, 6.5), (-6.0, -5.0)])
def test_a_wrong_angle_shifts_the_fitted_friction_as_predicted(true_deg, used_deg):
    scene = get_scene("sliding_block")
    fps, n = 60, 61
    truth = {"friction": 0.3, "initial_velocity": 1.5, "incline": true_deg}
    observed = Problem(scene, np.zeros((n, 3)), free=[], fps=fps).predict(truth)
    problem = Problem(
        scene, observed, free=["friction"], fixed={"initial_velocity": 1.5, "incline": used_deg}, fps=fps
    )
    # the formula only matches the deceleration; the wrong angle also turns the slide's
    # direction in 3D, which moves the fit by up to ~1 % more (uphill, 1 degree off)
    # golden-section search on the 1-D loss
    lo, hi = 0.2, 0.45
    g = (np.sqrt(5) - 1) / 2
    for _ in range(30):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if problem(problem.to_unit({"friction": a})) < problem(problem.to_unit({"friction": b})):
            hi = b
        else:
            lo = a
    fitted = (lo + hi) / 2
    expected = incline_joint.friction_bias(0.3, true_deg, used_deg)
    assert fitted == pytest.approx(expected, rel=0.02)
    assert abs(fitted - 0.3) > 0.005  # the shift is real, not lost in the tolerance
