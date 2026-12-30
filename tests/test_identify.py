import numpy as np
import pytest

from real2sim.identify import Problem, hessian, identify, jacobian, sloppiness
from real2sim.render import project
from real2sim.scenes import get_scene


def test_recovers_friction_and_launch_speed_of_sliding_block():
    scene = get_scene("sliding_block")
    truth = {"friction": 0.45, "initial_velocity": 2.6}
    obs = scene.rollout(truth, duration=1.0, fps=30).pos
    problem = Problem(scene, obs, free=["friction", "initial_velocity"], fps=30)
    res = identify(problem, seed=0, max_evals=400, target_loss=1e-9)
    assert res.estimate["friction"] == pytest.approx(0.45, rel=0.02)
    assert res.estimate["initial_velocity"] == pytest.approx(2.6, rel=0.02)
    assert res.history[-1][1] == pytest.approx(res.loss)


def test_recovers_from_pixel_tracks_through_the_camera():
    scene = get_scene("sliding_block")
    cam = scene.default_camera
    truth = {"friction": 0.25, "initial_velocity": 1.8}
    pix = project(cam, scene.rollout(truth, duration=1.0, fps=30).pos, 640, 480)
    problem = Problem(scene, pix, free=["friction", "initial_velocity"], fps=30, camera=cam)
    res = identify(problem, seed=1, max_evals=400, target_loss=1e-4)  # pixels^2
    assert res.estimate["friction"] == pytest.approx(0.25, rel=0.03)


def test_pixel_observations_require_a_camera():
    with pytest.raises(ValueError):
        Problem(get_scene("sliding_block"), np.zeros((10, 2)), free=["friction"])


def test_unit_space_roundtrip_and_fixed_parameters_are_kept():
    scene = get_scene("pendulum")
    problem = Problem(scene, np.zeros((11, 3)), free=["damping", "length"], fixed={"mass": 2.0})
    p = problem.to_params([0.3, 0.7])
    assert p["mass"] == 2.0
    assert problem.to_unit(p) == pytest.approx([0.3, 0.7])


def test_restarts_never_make_the_result_worse():
    scene = get_scene("sliding_block")
    obs = scene.rollout({"friction": 0.6}, duration=0.8, fps=30).pos
    problem = Problem(scene, obs, free=["friction"], fps=30)
    one = identify(problem, seed=3, max_evals=60)
    more = identify(problem, seed=3, max_evals=60, restarts=2)
    assert more.loss <= one.loss
    assert more.evals > one.evals


def test_hessian_of_quadratic():
    A = np.array([[2.0, 0.5], [0.5, 1.0]])
    H = hessian(lambda u: float(u @ A @ u), np.array([0.4, 0.6]))
    assert H == pytest.approx(2 * A, rel=1e-6)


def test_sloppiness_finds_the_mass_scale_symmetry_of_the_arm():
    """Scaling masses, damping and servo gain together leaves the motion unchanged."""
    scene = get_scene("two_link_arm")
    truth = {"mass1": 0.8, "mass2": 0.4, "damping": 0.1, "kp": 20.0}
    problem = Problem(scene, scene.rollout(truth, duration=1.5).pos, free=list(truth))
    sl = sloppiness(problem, problem.to_unit(truth), h=1e-3)  # smooth scene: small step is fine
    assert sl.relative()[0] < 1e-6
    assert sl.natural_direction(0) == pytest.approx(np.ones(4), abs=1e-3)
    assert "log kp" in sl.describe(0)


def test_sliding_block_mass_is_unobservable():
    scene = get_scene("sliding_block")
    truth = {"mass": 1.0, "friction": 0.3, "initial_velocity": 2.0}
    problem = Problem(scene, scene.rollout(truth, duration=1.0).pos, free=list(truth))
    J = jacobian(problem, problem.to_unit(truth))
    assert np.abs(J[:, 0]).max() < 1e-6 * np.abs(J).max()
    assert sloppiness(problem, problem.to_unit(truth)).describe(0) == "+1.00 log mass"


def test_laplace_intervals_cover_the_truth_under_tracking_noise():
    from real2sim.identify import laplace

    scene = get_scene("sliding_block")
    truth = {"friction": 0.35, "initial_velocity": 2.2}
    clean = scene.rollout(truth, duration=1.0, fps=30).pos
    hits, rel_widths = 0, []
    trials = 10
    for seed in range(trials):
        obs = clean + np.random.default_rng(seed).normal(0, 0.004, clean.shape)
        problem = Problem(scene, obs, free=list(truth), fps=30)
        res = identify(problem, seed=seed, max_evals=300)
        post = laplace(problem, res.u)
        lo, hi = post.interval("friction", k=2.0)
        hits += lo <= truth["friction"] <= hi
        rel_widths.append((hi - lo) / truth["friction"])
        assert post.noise_std == pytest.approx(0.004, rel=0.3)
    assert hits >= 8  # ~95 % nominal coverage
    assert 0.001 < np.median(rel_widths) < 0.2  # informative but not absurdly tight


def test_laplace_flags_unobservable_mass():
    from real2sim.identify import laplace

    scene = get_scene("sliding_block")
    truth = {"mass": 1.0, "friction": 0.3, "initial_velocity": 2.0}
    obs = scene.rollout(truth, duration=1.0, fps=30).pos
    obs = obs + np.random.default_rng(0).normal(0, 0.002, obs.shape)
    problem = Problem(scene, obs, free=list(truth), fps=30)
    post = laplace(problem, problem.to_unit(truth))
    assert post.unidentified == ["mass"]
    lo, hi = post.interval("mass")
    assert lo < 0.2 and hi > 5  # basically the whole prior range
    assert post.std["friction"] < 0.05


def test_curriculum_fits_growing_prefixes_and_counts_all_rollouts():
    from real2sim.identify import identify_curriculum

    scene = get_scene("pendulum")
    truth = {"length": 0.5, "damping": 0.08}
    obs = scene.rollout(truth, duration=2.0, fps=30).pos
    problem = Problem(scene, obs, free=list(truth), fps=30)
    res = identify_curriculum(problem, fractions=(0.3, 1.0), max_evals=150, seed=0)
    evals = [e for e, _ in res.history]
    assert evals == sorted(evals) and evals[-1] <= res.evals
    assert res.estimate["length"] == pytest.approx(0.5, rel=0.01)
    assert res.estimate["damping"] == pytest.approx(0.08, rel=0.05)


def _late_start(scene, truth, offset_steps, fps=30, duration=1.0):
    """Frames that start ``offset_steps`` physics steps after the release (exact samples)."""
    rate = round(1 / scene.timestep)
    fine = scene.rollout(truth, duration=duration + 0.1, fps=rate).pos
    idx = offset_steps + np.arange(int(round(duration * fps)) + 1) * (rate // fps)
    return fine[idx]


def test_time_offset_is_recovered_and_removes_the_velocity_bias():
    from real2sim.identify import TIME_OFFSET

    scene = get_scene("sliding_block")
    truth = {"friction": 0.4, "initial_velocity": 2.5}
    obs = _late_start(scene, truth, offset_steps=8)  # 8/600 s = 0.4 frame at 30 fps
    free = ["friction", "initial_velocity"]
    plain = identify(Problem(scene, obs, free=free, fps=30), seed=0, max_evals=400)
    shifted = identify(Problem(scene, obs, free=free + [TIME_OFFSET], fps=30), seed=0, max_evals=600)
    assert abs(plain.estimate["initial_velocity"] / 2.5 - 1) > 0.01  # half a frame matters
    assert shifted.estimate[TIME_OFFSET] == pytest.approx(8 / 600, abs=0.05 / 30)
    assert shifted.estimate["initial_velocity"] == pytest.approx(2.5, rel=0.003)
    assert shifted.estimate["friction"] == pytest.approx(0.4, rel=0.01)
    assert TIME_OFFSET not in shifted.params  # params stay valid scene parameters
    scene.rollout(shifted.params, duration=0.1)


def test_zero_time_offset_matches_the_plain_prediction():
    from real2sim.identify import TIME_OFFSET

    scene = get_scene("pendulum")
    obs = scene.rollout({"length": 0.4}, duration=1.0, fps=30).pos
    problem = Problem(scene, obs, free=["length", TIME_OFFSET], fps=30)
    p = {"length": 0.4}
    assert problem._shifted(p, 0.0) == pytest.approx(problem.predict(p), abs=1e-9)
    # before t = 0 the pendulum hangs at its release pose
    early = problem._shifted(p, -0.5 / 30)
    assert early[0] == pytest.approx(obs[0], abs=1e-12)


def _pendulum_clips(truth_shared, angles, duration=4.0, fps=30, noise=0.0, seed=0):
    from real2sim.identify import Problem

    scene = get_scene("pendulum")
    rng = np.random.default_rng(seed)
    fixed = {"mass": 0.5}
    problems = []
    for a in angles:
        obs = scene.rollout({**fixed, **truth_shared, "initial_angle": a}, duration=duration, fps=fps).pos
        obs = obs + rng.normal(0, noise, size=obs.shape)
        problems.append(Problem(scene, obs, free=[*truth_shared, "initial_angle"], fixed=fixed, fps=fps))
    return problems


def test_joint_problem_names_shared_and_per_clip_parameters():
    from real2sim.identify import JointProblem

    joint = JointProblem(_pendulum_clips({"damping": 0.05}, [0.5, 1.5], duration=1.0), shared=["damping"])
    assert joint.free == ["damping", "initial_angle[0]", "initial_angle[1]"]
    params = joint.to_params([0.5, 0.2, 0.8])
    assert joint.to_unit(params) == pytest.approx([0.5, 0.2, 0.8])
    clip1 = joint.clip_params(params, 1)
    assert clip1["mass"] == 0.5 and clip1["initial_angle"] == params["initial_angle[1]"]
    assert joint.predict(params).shape == joint.observed.shape


def test_joint_loss_is_the_frame_weighted_mean_of_the_clip_losses():
    from real2sim.identify import JointProblem

    problems = _pendulum_clips({"damping": 0.05}, [0.5, 1.5], duration=1.0)
    problems[1] = problems[1].prefix(0.5)  # clips of different length
    joint = JointProblem(problems, shared=["damping"])
    u = np.array([0.3, 0.4, 0.6])
    params = joint.to_params(u)
    l0 = problems[0](problems[0].to_unit(joint.clip_params(params, 0)))
    l1 = problems[1](problems[1].to_unit(joint.clip_params(params, 1)))
    n0, n1 = len(problems[0].observed), len(problems[1].observed)
    assert joint(u) == pytest.approx((n0 * l0 + n1 * l1) / (n0 + n1))


def test_joint_problem_rejects_clips_without_the_shared_parameter():
    from real2sim.identify import JointProblem

    problems = _pendulum_clips({"damping": 0.05}, [0.5], duration=0.5)
    with pytest.raises(ValueError):
        JointProblem(problems, shared=["length"])


def test_two_amplitudes_separate_viscous_and_dry_friction():
    """One swing can't tell damping from frictionloss (single-clip fits trade one for
    the other); two release angles can, because dry friction matters more at small
    amplitude. See docs/results/heldout.md."""
    from real2sim.identify import JointProblem

    truth = {"damping": 0.03, "frictionloss": 0.01}
    problems = _pendulum_clips(truth, [0.4, 1.6], duration=3.0, noise=1e-3, seed=1)
    res = identify(JointProblem(problems, shared=list(truth)), seed=1, max_evals=600)
    assert res.estimate["damping"] == pytest.approx(0.03, rel=0.1)
    assert res.estimate["frictionloss"] == pytest.approx(0.01, rel=0.2)
    assert res.estimate["initial_angle[1]"] == pytest.approx(1.6, abs=0.01)


def test_laplace_does_not_call_a_well_measured_friction_unidentified():
    """A pixel track with a free time offset: the offset (searched over +-1 frame) is by
    far the least sensitive direction in the unit box and the friction/speed pair the
    stiffest, 1000x apart. A relative eigenvalue cut called both friction and speed
    unidentified and gave friction the whole prior range; judged against the noise,
    friction is known to ~1 %."""
    from real2sim.identify import TIME_OFFSET, laplace
    from real2sim.render import project

    scene = get_scene("sliding_block")
    cam = scene.default_camera
    truth = {"friction": 0.55, "initial_velocity": 2.0, TIME_OFFSET: 0.004}
    world = Problem(scene, np.zeros((31, 3)), free=[], fps=30).predict(truth)
    px = project(cam, world, 320, 240) + np.random.default_rng(0).normal(0, 0.5, (31, 2))
    problem = Problem(scene, px, free=list(truth), fps=30, camera=cam, image_size=(320, 240))
    post = laplace(problem, problem.to_unit(truth))
    assert post.unidentified == []
    lo, hi = post.interval("friction")
    assert lo <= 0.55 <= hi and hi / lo < 1.1


def test_laplace_profiles_out_each_clips_start():
    """Two pendulum swings (1.6 and 0.4 rad), physics shared. The release angles are
    measured far better than any physics; left in the eigenvalue comparison they made
    damping look unidentified. Profiled out, damping gets a real interval."""
    from real2sim.identify import JointProblem, laplace

    scene = get_scene("pendulum")
    phys = {"length": 0.45, "damping": 0.03, "frictionloss": 0.01}
    problems = []
    for i, angle in enumerate((1.6, 0.4)):
        obs = scene.rollout({**phys, "initial_angle": angle, "mass": 0.5}, duration=4.0, fps=30).pos
        obs = obs + np.random.default_rng(i).normal(0, 0.002, obs.shape)
        problems.append(Problem(scene, obs, free=[*phys, "initial_angle"], fixed={"mass": 0.5}, fps=30))
    joint = JointProblem(problems, list(phys))
    post = laplace(joint, joint.to_unit({**phys, "initial_angle[0]": 1.6, "initial_angle[1]": 0.4}))
    assert "damping" not in post.unidentified
    lo, hi = post.interval("damping")
    assert lo <= 0.03 <= hi and hi / lo < 10
    assert post.std["initial_angle[0]"] < 0.05  # the start keeps a small variance of its own


def _dropped_frames_clip(truth):
    """A 30 fps slide whose phone dropped 3 frames after the 6th: (positions, times)."""
    fine = get_scene("sliding_block").rollout(truth, duration=1.0, fps=120).pos
    idx = np.r_[0:24:4, 36:120:4]
    return fine[idx], idx / 120


def test_frame_times_fit_a_clip_with_dropped_frames():
    scene = get_scene("sliding_block")
    truth = {"friction": 0.45, "initial_velocity": 2.6}
    obs, t = _dropped_frames_clip(truth)
    free = ["friction", "initial_velocity"]
    res = identify(Problem(scene, obs, free=free, fps=30, times=t), seed=0, max_evals=400, target_loss=1e-9)
    assert res.estimate["friction"] == pytest.approx(0.45, rel=0.01)
    assert res.estimate["initial_velocity"] == pytest.approx(2.6, rel=0.01)
    # taken as evenly spaced, the same frames give a slide that's too fast and too short
    even = identify(Problem(scene, obs, free=free, fps=30), seed=0, max_evals=400, target_loss=1e-9)
    assert even.estimate["friction"] > 0.5


def test_frame_times_with_time_offset_and_velocity_loss():
    scene = get_scene("sliding_block")
    truth = {"friction": 0.3, "initial_velocity": 2.0}
    obs, t = _dropped_frames_clip(truth)
    p = Problem(scene, obs, free=["friction", "initial_velocity", "time_offset"], fps=30, times=t + 5.0, loss="pos+vel")
    assert p.frame_times[0] == 0.0  # the stamps are moved to start at the first frame
    assert p(p.to_unit({**truth, "time_offset": 0.0})) < 1e-8
    assert p.prefix(0.5).times == pytest.approx(p.times[: len(p.prefix(0.5).observed)])


@pytest.mark.parametrize("times", [np.arange(5) / 30, np.array([0, 0.1, 0.1, 0.2, 0.3, 0.4])])
def test_frame_times_must_match_and_increase(times):
    with pytest.raises(ValueError):
        Problem(get_scene("sliding_block"), np.zeros((6, 3)), free=["friction"], times=times)


def test_slow_motion_slide_at_240_fps_recovers_friction():
    """The capture guide asks for 240 fps where the phone has it. 1/240 s is 2.5 physics
    steps, and the sim used to step 2 per frame: it covered only 80 % of the video's time and the
    fit gave friction 0.70 for a true 0.45."""
    scene = get_scene("sliding_block")
    truth = {"friction": 0.45, "initial_velocity": 2.4}
    fine = scene.rollout(truth, duration=1.01, fps=1.0 / scene.timestep)
    t = np.arange(241) / 240
    observed = np.stack([np.interp(t, fine.t, fine.pos[:, k]) for k in range(3)], axis=1)
    result = identify(Problem(scene, observed, fps=240, free=list(truth)), max_evals=300, restarts=0)
    assert result.params["friction"] == pytest.approx(0.45, rel=0.01)
    assert result.params["initial_velocity"] == pytest.approx(2.4, rel=0.01)
