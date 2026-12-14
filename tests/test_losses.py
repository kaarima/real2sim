import numpy as np
import pytest

from real2sim.losses import (
    LOSSES,
    dtw,
    finite_difference,
    position_loss,
    resample,
    shifted_position_loss,
    velocity_loss,
)


def naive_dtw(a, b):
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = np.sum((a[i - 1] - b[j - 1]) ** 2)
            D[i, j] = c + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m]


def test_position_loss_basic_and_nan_rows_ignored():
    a = np.zeros((4, 2))
    b = np.ones((4, 2))
    assert position_loss(a, b) == pytest.approx(2.0)
    b[1] = np.nan
    assert position_loss(a, b) == pytest.approx(2.0)
    assert position_loss(a, np.full((4, 2), np.nan)) == float("inf")


def test_finite_difference_of_linear_motion_is_constant():
    t = np.arange(10) * 0.1
    x = np.column_stack([3 * t, -t])
    assert finite_difference(x, 0.1) == pytest.approx(np.tile([3.0, -1.0], (10, 1)))
    assert velocity_loss(x, x + 5.0, 0.1) == pytest.approx(0.0)  # offset has no velocity error


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dtw_matches_naive_reference(seed):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(17, 2)), rng.normal(size=(23, 2))
    cost, path = dtw(a, b)
    assert cost * len(path) == pytest.approx(naive_dtw(a, b))
    # path is monotone, starts and ends at the corners, uses unit steps
    assert path[0] == (0, 0) and path[-1] == (16, 22)
    steps = np.diff(np.array(path), axis=0)
    assert np.all(steps >= 0) and np.all(steps.sum(axis=1) >= 1) and np.all(steps <= 1)
    # the path cost adds up to the DTW cost
    assert sum(np.sum((a[i] - b[j]) ** 2) for i, j in path) == pytest.approx(naive_dtw(a, b))


def test_dtw_forgives_timing_warps_that_position_loss_punishes():
    t = np.linspace(0, 1, 80)
    a = np.column_stack([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)])
    tw = t**1.3  # same path, different speed profile
    b = np.column_stack([np.sin(2 * np.pi * tw), np.cos(2 * np.pi * tw)])
    assert dtw(a, b)[0] < 0.05 * position_loss(a, b)


def test_dtw_band_never_beats_unconstrained_and_identity_is_zero():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(30, 3)), rng.normal(size=(30, 3))
    full = dtw(a, b)[0] * len(dtw(a, b)[1])
    banded_cost, banded_path = dtw(a, b, band=2)
    assert banded_cost * len(banded_path) >= full - 1e-9
    assert all(abs(i - j) <= 2 for i, j in banded_path)
    assert dtw(a, a)[0] == 0.0


def test_resample_and_shifted_loss_recover_a_delay():
    dt = 1 / 60
    t = np.arange(120) * dt
    sim = np.column_stack([np.sin(3 * t), 0.5 * t**2])
    delay = 0.1
    obs = resample(t, sim, t - delay)  # obs(t) = sim(t - delay)
    loss, shift = shifted_position_loss(sim, obs, dt, max_shift=0.2, n_shifts=81)
    assert shift == pytest.approx(delay, abs=0.006)
    assert loss < 1e-5
    assert np.isnan(obs[0]).all()  # before the start of sim


@pytest.mark.parametrize("name", sorted(LOSSES))
def test_registered_losses_are_zero_on_identical_and_positive_otherwise(name):
    t = np.linspace(0, 1, 50)
    a = np.column_stack([t, t**2])
    assert LOSSES[name](a, a, 0.02) == pytest.approx(0.0, abs=1e-12)
    assert LOSSES[name](a, a + [0.1, 0.0], 0.02) > 0 or name == "velocity"


def test_trajectory_error_is_rms_distance_in_input_units():
    from real2sim.losses import trajectory_error

    real = np.zeros((4, 2))
    sim = np.array([[3.0, 4.0], [0.0, 0.0], [3.0, 4.0], [0.0, 0.0]])  # 5 px off on half the frames
    assert trajectory_error(real, sim) == pytest.approx(np.sqrt(12.5))
    assert trajectory_error(real, real) == 0.0


def test_trajectory_error_skips_lost_frames_and_uses_common_length():
    from real2sim.losses import trajectory_error

    real = np.array([[0.0, 0.0, 0.0], [np.nan, np.nan, np.nan], [1.0, 0.0, 0.0]])
    sim = np.array([[0.0, 0.0, 0.1], [9.0, 9.0, 9.0], [1.0, 0.0, 0.1], [5.0, 5.0, 5.0]])
    assert trajectory_error(real, sim) == pytest.approx(0.1)
    assert trajectory_error(np.full((3, 2), np.nan), np.zeros((3, 2))) == float("inf")
