import numpy as np
import pytest

from real2sim.identify import Problem
from real2sim.render import project
from real2sim.scenes import get_scene
from real2sim.validate import predict_heldout


def _block_clip(friction=0.6, v0=3.0, noise=0.3, seed=0):
    scene = get_scene("sliding_block")
    cam = scene.default_camera
    pos = scene.rollout({"friction": friction, "initial_velocity": v0}, duration=1.0, fps=30).pos
    px = project(cam, pos, 320, 240) + np.random.default_rng(seed).normal(0, noise, size=(len(pos), 2))
    return Problem(scene, px, free=["friction", "initial_velocity"], fps=30, camera=cam, image_size=(320, 240))


def test_true_physics_predicts_the_held_out_clip_to_the_noise_level():
    held = predict_heldout(_block_clip(), {"friction": 0.6})
    assert held.start["initial_velocity"] == pytest.approx(3.0, rel=0.02)
    assert held.warmup_frames == 8  # 25 % of 31 frames
    assert held.rmse_warmup < 0.6
    assert held.rmse_future < 1.0


def test_wrong_physics_shows_up_in_the_future_not_in_the_warmup():
    good = predict_heldout(_block_clip(), {"friction": 0.6})
    bad = predict_heldout(_block_clip(), {"friction": 0.45})
    assert bad.rmse_warmup < 3.0  # the start can still be fitted (roughly)...
    assert bad.rmse_future > 5 * good.rmse_future  # ...but the block slides too far
    assert bad.final_error > 10.0


def test_clip_with_nothing_of_its_own_is_a_plain_rollout():
    scene = get_scene("two_link_arm")
    truth = {"mass1": 0.5, "mass2": 0.3, "damping": 0.05, "kp": 10.0}
    obs = scene.rollout(truth, duration=1.0, fps=30).pos
    held = predict_heldout(Problem(scene, obs, free=list(truth), fps=30), truth)
    assert held.start == {} and held.warmup_frames == 0
    assert held.rmse_future < 1e-9
