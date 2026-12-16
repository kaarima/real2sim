import numpy as np
import pytest

from real2sim.identify import Posterior, Problem, identify, laplace
from real2sim.randomize import Randomization
from real2sim.scenes import get_scene


def _hand_posterior(cov, mean=None):
    """Pendulum damping and frictionloss (both log), plus a release angle and an offset."""
    scene = get_scene("pendulum")
    specs = [scene.spec("damping"), scene.spec("frictionloss"), scene.spec("initial_angle")]
    from real2sim.identify import TIME_OFFSET
    from real2sim.scenes import ParamSpec

    specs.append(ParamSpec(TIME_OFFSET, 0.0, -0.03, 0.03))
    mean = mean or {"damping": 0.05, "frictionloss": 0.01, "initial_angle": 1.2, TIME_OFFSET: 0.001}
    return Posterior(mean=mean, cov=np.asarray(cov, float), noise_std=1.0, specs=specs, unidentified=[])


def test_physics_only_by_default_and_starts_are_fixed():
    post = _hand_posterior(np.diag([0.01, 0.01, 0.001, 1e-6]))
    dr = Randomization.from_posterior(post, get_scene("pendulum"))
    assert dr.names == ["damping", "frictionloss"]
    assert dr.fixed == {"initial_angle": 1.2}
    for p in dr.sample(20, rng=0):
        assert p["initial_angle"] == 1.2 and "time_offset" not in p


def test_samples_keep_the_posterior_correlation_and_the_box_does_not():
    """Damping and dry friction trade off (corr -0.9): the posterior samples follow the
    trade-off, the uniform box over the same ranges ignores it."""
    sd = 0.2
    c = -0.9 * sd * sd
    post = _hand_posterior([[sd**2, c, 0, 0], [c, sd**2, 0, 0], [0, 0, 1e-3, 0], [0, 0, 0, 1e-6]])
    dr = Randomization.from_posterior(post, get_scene("pendulum"), k=3.0)
    z = np.log([[p["damping"], p["frictionloss"]] for p in dr.sample(4000, rng=1)])
    assert np.corrcoef(z.T)[0, 1] == pytest.approx(-0.9, abs=0.03)
    assert z.std(axis=0) == pytest.approx([sd, sd], rel=0.05)
    u = np.log([[p["damping"], p["frictionloss"]] for p in dr.uniform(4000, rng=1)])
    assert abs(np.corrcoef(u.T)[0, 1]) < 0.05


def test_samples_stay_inside_k_sigma_and_the_parameter_range():
    post = _hand_posterior(np.diag([16.0, 0.01, 1e-3, 1e-6]))  # damping: e^(+-8) is wider than its range
    dr = Randomization.from_posterior(post, get_scene("pendulum"), k=2.0)
    spec = get_scene("pendulum").spec("damping")
    lo, hi = dr.ranges()["damping"]
    assert lo == pytest.approx(spec.low) and hi == pytest.approx(spec.high)
    flo, fhi = dr.ranges()["frictionloss"]
    assert flo == pytest.approx(0.01 * np.exp(-0.2)) and fhi == pytest.approx(0.01 * np.exp(0.2))
    for p in dr.sample(300, rng=2) + dr.uniform(300, rng=2):
        assert dr.contains(p)


def test_inflate_and_floor_widen_a_tight_posterior():
    post = _hand_posterior(np.diag([1e-8, 1e-8, 1e-3, 1e-6]))
    tight = Randomization.from_posterior(post, get_scene("pendulum"))
    assert tight.std == pytest.approx([1e-4, 1e-4])
    assert Randomization.from_posterior(post, get_scene("pendulum"), inflate=3.0).std == pytest.approx([3e-4, 3e-4])
    floored = Randomization.from_posterior(post, get_scene("pendulum"), min_rel=0.05)
    assert floored.std == pytest.approx([np.log(1.05)] * 2)
    lo, hi = floored.ranges()["damping"]
    assert (lo, hi) == pytest.approx((0.05 / 1.05**2, 0.05 * 1.05**2))


def test_prior_is_the_whole_parameter_range():
    scene = get_scene("sliding_block")
    dr = Randomization.prior(scene, ["friction"], fixed={"initial_velocity": 2.0})
    assert dr.ranges()["friction"] == pytest.approx((0.05, 1.0))
    f = np.array([p["friction"] for p in dr.uniform(2000, rng=0)])
    assert f.min() >= 0.05 and f.max() <= 1.0
    assert np.median(f) == pytest.approx(np.sqrt(0.05 * 1.0), rel=0.1)  # log-uniform


def test_ranges_from_a_real_fit_cover_the_truth():
    """Sliding block tracked with 4 mm noise: the 2-sigma friction range from the fit
    contains the true friction and is far narrower than the prior."""
    scene = get_scene("sliding_block")
    truth = {"friction": 0.55, "initial_velocity": 2.4}
    obs = scene.rollout(truth, duration=1.0, fps=30).pos
    obs = obs + np.random.default_rng(0).normal(0, 0.004, obs.shape)
    problem = Problem(scene, obs, free=list(truth), fps=30)
    res = identify(problem, seed=0, max_evals=300)
    dr = Randomization.from_posterior(laplace(problem, res.u), scene)
    assert dr.names == ["friction"]
    lo, hi = dr.ranges()["friction"]
    assert lo <= truth["friction"] <= hi
    assert hi / lo < 1.2  # the prior spans a factor 20
