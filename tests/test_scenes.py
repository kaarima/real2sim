import math

import numpy as np
import pytest

from real2sim.scenes import (
    SCENES,
    BouncingBall,
    ParamSpec,
    SlidingBlockParams,
    get_scene,
    simulate_sliding_block,
)


def test_block_stops_roughly_where_coulomb_friction_predicts():
    p = SlidingBlockParams(mass=1.0, friction=0.3, initial_velocity=2.0)
    _, pos = simulate_sliding_block(p, duration=1.5)
    expected = p.initial_velocity**2 / (2 * p.friction * 9.81)  # v^2 / (2 mu g)
    assert abs(pos[-1, 0] - expected) / expected < 0.1


def test_higher_friction_means_shorter_slide():
    _, low = simulate_sliding_block(SlidingBlockParams(friction=0.2))
    _, high = simulate_sliding_block(SlidingBlockParams(friction=0.5))
    assert high[-1, 0] < low[-1, 0]
    assert np.all(np.isfinite(low)) and np.all(np.isfinite(high))


@pytest.mark.parametrize("name", sorted(SCENES))
def test_every_scene_rolls_out_finite_at_requested_fps(name):
    scene = get_scene(name)
    traj = scene.rollout(duration=1.0, fps=30)
    assert traj.pos.shape == (31, 3)
    assert traj.qpos.shape[0] == 31
    assert np.all(np.isfinite(traj.pos))
    assert traj.t[0] == 0.0
    assert traj.fps == pytest.approx(30.0)
    assert set(traj.params) == {s.name for s in scene.params}


@pytest.mark.parametrize("name", sorted(SCENES))
def test_defaults_are_inside_bounds(name):
    for s in get_scene(name).params:
        assert s.low <= s.default <= s.high, s


def test_unknown_parameter_is_rejected():
    with pytest.raises(KeyError):
        get_scene("pendulum").rollout({"masss": 1.0})


def test_param_spec_unit_mapping_roundtrip():
    lin = ParamSpec("a", 1.0, -2.0, 4.0)
    log = ParamSpec("b", 1.0, 0.01, 100.0, log=True)
    for s, v in [(lin, 3.1), (log, 0.37)]:
        assert s.from_unit(s.to_unit(v)) == pytest.approx(v)
    assert log.to_unit(1.0) == pytest.approx(0.5)  # geometric midpoint
    assert lin.from_unit(2.0) == 4.0  # clipped


def _bounce_peaks(z):
    return [z[i] for i in range(1, len(z) - 1) if z[i] > z[i - 1] and z[i] >= z[i + 1] and z[i] > 1e-3]


@pytest.mark.parametrize("e", [0.4, 0.8])
def test_bounce_height_ratio_matches_restitution(e):
    ball = BouncingBall()
    h0 = 0.8
    traj = ball.rollout(
        {"restitution": e, "drop_height": h0, "air_drag": 1e-4, "lateral_velocity": 0.0}, duration=1.5, fps=600
    )
    peaks = _bounce_peaks(traj.pos[:, 2] - ball.radius)
    measured = math.sqrt(peaks[0] / (h0 - ball.radius))  # e = sqrt(h1 / h0)
    assert measured == pytest.approx(e, abs=0.03)


def test_rolling_cylinder_rolls_straight_and_resistance_slows_it():
    scene = get_scene("rolling_cylinder")
    low = scene.rollout({"rolling_friction": 0.001})
    high = scene.rollout({"rolling_friction": 0.01})
    assert np.ptp(low.qpos[:, 1]) < 1e-3  # no sideways drift
    assert low.qpos[-1, 0] > high.qpos[-1, 0] > 0.1


def test_pendulum_period_matches_small_angle_theory():
    scene = get_scene("pendulum")
    L = 0.6
    traj = scene.rollout(
        {"length": L, "initial_angle": 0.15, "damping": 1e-4, "frictionloss": 1e-5}, duration=4.0, fps=600
    )
    theta = traj.qpos[:, 0]
    crossings = np.where(np.diff(np.sign(theta)) != 0)[0]
    period = 2 * np.mean(np.diff(traj.t[crossings]))
    assert period == pytest.approx(2 * math.pi * math.sqrt(L / 9.81), rel=0.02)


def test_pendulum_damping_decays_amplitude():
    scene = get_scene("pendulum")
    light = scene.rollout({"damping": 1e-3})
    heavy = scene.rollout({"damping": 0.2})
    assert np.abs(heavy.qpos[-60:, 0]).max() < np.abs(light.qpos[-60:, 0]).max()


def test_arm_follows_command_better_with_higher_gain():
    scene = get_scene("two_link_arm")

    def tracking_error(kp):
        traj = scene.rollout({"kp": kp}, duration=2.0)
        cmd = np.array([scene.command(t) for t in traj.t])
        return np.sqrt(np.mean((traj.qpos - cmd) ** 2))

    assert tracking_error(80.0) < tracking_error(5.0)


@pytest.mark.parametrize("name", sorted(SCENES))
def test_tracked_point_is_consistent_with_recorded_state(name):
    """The tracked position must belong to the same instant as qpos (used for rendering)."""
    import mujoco

    scene = get_scene(name)
    traj = scene.rollout(duration=0.5, fps=30)
    model, data, _ = scene.build()
    site = model.site(scene.tracked).id
    for q, p in zip(traj.qpos, traj.pos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        assert data.site_xpos[site] == pytest.approx(p, abs=1e-9)


def test_bounce_does_not_depend_on_impact_phase_within_a_timestep():
    """Tiny changes of drop height shift the impact between solver steps; the effective
    restitution must stay smooth, otherwise identification sees a rugged loss."""
    ball = BouncingBall()
    effective = []
    for h0 in np.linspace(0.79, 0.81, 21):  # 2 cm of drop height: impacts cross several steps
        traj = ball.rollout({"restitution": 0.8, "drop_height": h0, "air_drag": 1e-4, "lateral_velocity": 0.0},
                            duration=0.9, fps=2400)
        z = traj.pos[:, 2] - ball.radius
        i = int(np.argmin(z))
        effective.append(math.sqrt(z[i:].max() / (h0 - ball.radius)))
    # one step per 1/2400 s gave a 2.2 % sawtooth; contact sub-steps bring it to ~0.15 %
    assert np.ptp(effective) < 0.004


def test_contact_substeps_only_refine_steps_near_the_floor():
    class Counting(BouncingBall):
        calls = 0

        def _control(self, model, data, p):
            Counting.calls += 1
            super()._control(model, data, p)

    ball = Counting()
    model, data, p = ball.build({"drop_height": 1.0})
    coarse = model.opt.timestep
    ball._step(model, data, p)  # far above the floor: one ordinary step
    assert Counting.calls == 1
    assert data.time == pytest.approx(coarse)
    data.qpos[2] = ball.radius + 1e-5  # about to touch: same total time, in small steps
    t0 = data.time
    ball._step(model, data, p)
    assert Counting.calls == 1 + ball.contact_substeps
    assert data.time - t0 == pytest.approx(coarse)
    assert model.opt.timestep == coarse  # restored for the next flight step


@pytest.mark.parametrize("name", sorted(SCENES))
def test_start_parameters_are_scene_parameters_and_physics_is_the_rest(name):
    scene = SCENES[name]
    names = [s.name for s in scene.params]
    assert set(scene.start) <= set(names)
    assert set(scene.geometry) <= set(names)
    assert scene.physics() == [n for n in names if n not in scene.start and n not in scene.geometry]


def test_start_parameters_describe_the_launch():
    assert SCENES["sliding_block"].start == ("initial_velocity", "incline")
    assert "restitution" in SCENES["bouncing_ball"].physics()
    assert "initial_angle" not in SCENES["pendulum"].physics()


def test_a_rolling_can_can_be_tracked_at_its_centre_or_its_rim():
    scene = get_scene("rolling_cylinder")
    assert scene.targets[0] == scene.tracked == "marker"
    rim = scene.rollout(duration=1.0, fps=30)
    centre = scene.rollout(duration=1.0, fps=30, target="center")
    assert np.allclose(centre.qpos, rim.qpos)
    assert np.allclose(centre.pos, centre.qpos[:, :3])  # the middle of the axis, the body frame
    # the marker turns around the axis at 0.7 r, on the end cap facing the camera (-y)
    d = rim.pos - centre.pos
    assert np.allclose(np.hypot(d[:, 0], d[:, 2]), 0.7 * scene.radius, atol=1e-6)
    assert np.allclose(d[:, 1], -0.062, atol=1e-6)


def test_unknown_target_is_rejected():
    with pytest.raises(ValueError, match="center"):
        get_scene("rolling_cylinder").site("rim")
    with pytest.raises(ValueError):
        get_scene("pendulum").rollout(duration=0.1, target="center")


@pytest.mark.parametrize("name", ["sliding_block", "pendulum", "bouncing_ball"])
@pytest.mark.parametrize("fps", [240, 1000, 29.97])
def test_rollout_samples_at_the_frame_times_when_fps_does_not_divide_the_step(name, fps):
    """A 240 fps slow-motion clip: 1/240 s is 2.5 physics steps of 1/600 s. Frame i must
    still be the state at i / fps, not at a whole number of steps (the sim then covered only
    80 % of the video's time)."""
    scene = get_scene(name)
    traj = scene.rollout(duration=0.4, fps=fps)
    n = int(round(0.4 * fps)) + 1
    assert len(traj.t) == n
    assert traj.t == pytest.approx(np.arange(n) / fps, abs=1e-9)
    fine = scene.rollout(duration=0.41, fps=1.0 / scene.timestep)
    for k in range(3):
        ref = np.interp(traj.t, fine.t, fine.pos[:, k])
        assert traj.pos[:, k] == pytest.approx(ref, abs=1e-6)


def test_arm_default_unchanged_by_link_params():
    scene = get_scene("two_link_arm")
    a = scene.rollout(duration=0.5)
    b = scene.rollout({"link1": 0.3, "link2": 0.3}, duration=0.5)
    np.testing.assert_allclose(a.pos, b.pos)
    assert "link1" not in scene.physics() and "kp" in scene.physics()


def test_arm_link_lengths_move_the_marker():
    from real2sim.scenes import TwoLinkArm

    scene = TwoLinkArm.with_command([0.0, 1.0], np.zeros((2, 2)))
    model, data, _ = scene.build({"link1": 0.25, "link2": 0.4})
    # at the first targets (both joints at 0) the arm points straight out along +x
    np.testing.assert_allclose(data.site_xpos[model.site("marker").id], [0.65, 0.0, scene.base_height], atol=1e-9)


def test_arm_follows_recorded_command_from_its_first_pose():
    from real2sim.scenes import TwoLinkArm

    t = np.linspace(2.0, 4.0, 41)  # a log that doesn't start at 0
    q = np.stack([0.3 + 0.4 * np.sin(2 * (t - 2.0)), -0.5 + 0.2 * (t - 2.0)], axis=1)
    scene = TwoLinkArm.with_command(t, q)
    assert scene.command(0.0) == pytest.approx(tuple(q[0]))
    assert scene.command(10.0) == pytest.approx(tuple(q[-1]))  # held after the log ends
    traj = scene.rollout({"kp": 60.0, "damping": 0.2}, duration=2.0)
    np.testing.assert_allclose(traj.qpos[0], q[0])  # starts at rest at the first targets
    cmd = np.array([scene.command(ti) for ti in traj.t])
    assert np.sqrt(np.mean((traj.qpos - cmd) ** 2)) < 0.1
    # a different command gives a different motion: the table is really used
    other = get_scene("two_link_arm").rollout({"kp": 60.0, "damping": 0.2}, duration=2.0)
    assert np.abs(other.pos - traj.pos).max() > 0.05


@pytest.mark.parametrize(
    "times, targets, msg",
    [
        ([0.0], np.zeros((1, 2)), "at least 2"),
        ([0.0, 1.0], np.zeros((2, 3)), "2 x 2"),
        ([0.0, 0.0], np.zeros((2, 2)), "increase"),
        ([0.0, np.nan], np.zeros((2, 2)), "missing"),
    ],
)
def test_arm_rejects_bad_commands(times, targets, msg):
    from real2sim.scenes import TwoLinkArm

    with pytest.raises(ValueError, match=msg):
        TwoLinkArm.with_command(times, targets)
