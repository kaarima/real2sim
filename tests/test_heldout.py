import numpy as np
import pytest

from real2sim.heldout import compare, forecast
from real2sim.render import project
from real2sim.scenes import SCENES, get_scene

W, H = 640, 480


def _pixels(scene, params, duration, fps, noise=0.3, seed=0):
    pos = scene.rollout(params, duration=duration, fps=fps).pos
    px = project(scene.default_camera, pos, W, H)
    return px + np.random.default_rng(seed).normal(0, noise, px.shape)


def test_every_scene_declares_valid_initial_conditions():
    for scene in SCENES.values():
        names = {s.name for s in scene.params}
        assert set(scene.initial_conditions) <= names
        phys = scene.physics(scene.defaults())
        assert set(phys) == names - set(scene.initial_conditions)


def test_true_physics_forecasts_a_new_release_angle():
    scene = get_scene("pendulum")
    truth = {"length": 0.6, "damping": 0.05, "frictionloss": 0.002}
    obs = _pixels(scene, {**truth, "initial_angle": 1.7}, duration=3.0, fps=30)
    fc = forecast(scene, {**truth, "initial_angle": 0.4}, obs, 30, camera=scene.default_camera, image_size=(W, H))
    assert fc.initial["initial_angle"] == pytest.approx(1.7, abs=0.02)  # estimated, not taken from physics
    assert fc.fit_frames == round(0.25 * len(obs))
    assert fc.error_future < 1.0  # px: only noise and the short prefix


def test_wrong_physics_shows_up_only_in_the_future_frames():
    scene = get_scene("sliding_block")
    truth = {"friction": 0.5}
    obs = _pixels(scene, {**truth, "initial_velocity": 2.6}, duration=1.0, fps=30)
    out = compare(
        scene,
        {"true": truth, "default": scene.defaults()},
        obs,
        30,
        camera=scene.default_camera,
        image_size=(W, H),
    )
    assert out["true"].error_future < 1.0
    # the default friction (0.3) still fits the first quarter but overshoots later
    assert out["default"].error_fit < 5.0
    assert out["default"].error_future > 10 * out["true"].error_future


def test_scene_without_initial_conditions_is_a_plain_prediction():
    scene = get_scene("two_link_arm")
    truth = scene.defaults()
    traj = scene.rollout(truth, duration=0.5, fps=30)
    fc = forecast(scene, truth, traj.pos, 30)
    assert fc.initial == {}
    assert fc.error_future == pytest.approx(0.0, abs=1e-9)
