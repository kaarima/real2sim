import numpy as np
import pytest

from real2sim.gradient import fd_adam, levenberg_marquardt
from real2sim.identify import Problem
from real2sim.scenes import get_scene


def rosen_residual(x):
    # Rosenbrock in [0,1]^2 after mapping u -> 4u - 2
    y = 4 * x - 2
    return np.array([10 * (y[1] - y[0] ** 2), 1 - y[0]])


def test_lm_solves_rosenbrock_in_few_evaluations():
    res = levenberg_marquardt(rosen_residual, [0.2, 0.8], h=1e-6, max_evals=400)
    assert res.f < 1e-12
    assert 4 * res.x - 2 == pytest.approx([1, 1], abs=1e-5)
    assert res.evals < 200


def test_lm_linear_least_squares_is_one_step():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(20, 3))
    x_true = np.array([0.2, 0.5, 0.7])
    b = A @ x_true
    res = levenberg_marquardt(lambda x: A @ x - b, [0.5, 0.5, 0.5], lam0=1e-9, h=1e-4)
    assert res.x == pytest.approx(x_true, abs=1e-6)
    assert res.iterations <= 3


def test_lm_respects_bounds():
    res = levenberg_marquardt(lambda x: x - np.array([1.5, -0.5]), [0.5, 0.5], h=1e-4)
    assert res.x == pytest.approx([1.0, 0.0])


def test_fd_adam_on_quadratic():
    res = fd_adam(lambda x: float(np.sum((x - 0.3) ** 2)), [0.9, 0.1], lr=0.05, h=1e-4, max_evals=900)
    assert res.x == pytest.approx([0.3, 0.3], abs=0.02)
    assert [f for _, f in res.history] == sorted([f for _, f in res.history], reverse=True)


def test_problem_residuals_match_position_loss_and_lm_identifies_pendulum():
    scene = get_scene("pendulum")
    truth = {"length": 0.55, "damping": 0.1, "initial_angle": 0.9}
    obs = scene.rollout(truth, duration=2.0, fps=30).pos
    obs[5] = np.nan  # a lost frame
    problem = Problem(scene, obs, free=list(truth), fps=30)
    u = np.array([0.4, 0.5, 0.5])
    r = problem.residuals(u)
    assert r @ r == pytest.approx(problem(u))
    res = levenberg_marquardt(problem.residuals, problem.to_unit({"length": 0.5, "damping": 0.05, "initial_angle": 1.0}))
    est = problem.to_params(res.x)
    for k, v in truth.items():
        assert est[k] == pytest.approx(v, rel=0.01)
