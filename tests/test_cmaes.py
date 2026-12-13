import numpy as np
import pytest

from real2sim.cmaes import CMAES, minimize


def sphere(x):
    return float(np.sum(x**2))


def rosenbrock(x):
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def ellipsoid(x):
    n = len(x)
    return float(np.sum(10 ** (6 * np.arange(n) / (n - 1)) * x**2))


def rastrigin(x):
    return float(10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x)))


@pytest.mark.parametrize("n", [2, 5, 10])
def test_sphere(n):
    res = minimize(sphere, np.full(n, 3.0), 2.0, seed=1, target_f=1e-10)
    assert res.f < 1e-10
    assert np.allclose(res.x, 0, atol=1e-4)


def test_rosenbrock_5d():
    res = minimize(rosenbrock, np.zeros(5), 0.5, seed=0, target_f=1e-10, max_evals=20000)
    assert res.f < 1e-8
    assert np.allclose(res.x, 1, atol=1e-3)


def test_ill_conditioned_ellipsoid_learns_the_scaling():
    """Condition number 1e6: plain isotropic ES would crawl, CMA learns the metric."""
    res = minimize(ellipsoid, np.ones(6), 1.0, seed=2, target_f=1e-10, max_evals=20000)
    assert res.f < 1e-10
    assert res.evals < 8000


def test_rastrigin_with_large_population_finds_global_basin():
    res = minimize(rastrigin, np.full(3, 2.5), 2.0, popsize=60, seed=3, max_evals=30000, target_f=1e-8)
    assert res.f < 1e-6


def test_respects_bounds_and_finds_constrained_optimum():
    # unconstrained minimum at (2, -2) lies outside the box [0, 1]^2 -> optimum (1, 0)
    calls = []

    def f(x):
        calls.append(x.copy())
        return float((x[0] - 2) ** 2 + (x[1] + 2) ** 2)

    res = minimize(f, [0.5, 0.5], 0.3, bounds=(0, 1), seed=4, max_evals=3000)
    assert np.all(np.array(calls) >= 0) and np.all(np.array(calls) <= 1)
    assert res.x == pytest.approx([1.0, 0.0], abs=1e-4)


def test_non_finite_objective_values_are_ranked_last():
    def f(x):
        return float("nan") if x[0] < 0 else float((x[0] - 1) ** 2 + x[1] ** 2)

    res = minimize(f, [2.0, 1.0], 0.5, seed=5, target_f=1e-10, max_evals=5000)
    assert res.f < 1e-8


def test_same_seed_same_result_and_history_is_monotone():
    a = minimize(sphere, [1.0, 2.0], 0.5, seed=9, max_evals=600)
    b = minimize(sphere, [1.0, 2.0], 0.5, seed=9, max_evals=600)
    assert np.array_equal(a.x, b.x)
    best = [h[1] for h in a.history]
    assert all(x >= y for x, y in zip(best, best[1:]))


def test_default_population_size_and_weights():
    es = CMAES(np.zeros(10), 1.0)
    assert es.lam == 4 + int(3 * np.log(10))
    assert es.weights.sum() == pytest.approx(1.0)
    assert np.all(np.diff(es.weights) < 0)
    with pytest.raises(ValueError):
        es.tell(np.zeros((3, 10)), [0, 0, 0])
