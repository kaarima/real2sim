import numpy as np
import pytest

from real2sim.identify import TIME_OFFSET
from real2sim.joint import JointProblem, identify_joint
from real2sim.render import project
from real2sim.scenes import get_scene

W, H, FPS = 640, 480, 30


def _pixels(scene, params, duration, noise=0.0, seed=0):
    pos = scene.rollout(params, duration=duration, fps=FPS).pos
    px = project(scene.default_camera, pos, W, H)
    return px + np.random.default_rng(seed).normal(0, noise, px.shape)


def _block_problem(speeds=(1.5, 2.5), durations=(1.0, 1.2), noise=0.0, local=("initial_velocity",)):
    scene = get_scene("sliding_block")
    obs = [
        _pixels(scene, {"friction": 0.5, "initial_velocity": v}, d, noise, seed=i)
        for i, (v, d) in enumerate(zip(speeds, durations))
    ]
    jp = JointProblem.build(
        scene, obs, shared=["friction"], local=list(local), fps=FPS, camera=scene.default_camera, image_size=(W, H)
    )
    return scene, jp


def test_joint_vector_layout_is_shared_then_each_clips_locals():
    _, jp = _block_problem()
    assert jp.size == 3 and jp.local == [["initial_velocity"], ["initial_velocity"]]
    u = jp.join([0.1], [[0.2], [0.3]])
    assert np.allclose(jp.clip_u(u, 0), [0.1, 0.2])
    assert np.allclose(jp.clip_u(u, 1), [0.1, 0.3])
    assert set(jp.shared_params(u)) == {"friction"}
    assert set(jp.clip_params(u, 1)) == {"friction", "initial_velocity"}


def test_truth_has_zero_loss_and_residuals_match_the_loss():
    scene, jp = _block_problem()
    clip_us = [p.to_unit({"friction": 0.5, "initial_velocity": v})[1:] for p, v in zip(jp.clips, (1.5, 2.5))]
    truth = jp.join([jp.clips[0].to_unit({"friction": 0.5, "initial_velocity": 1.5})[0]], clip_us)
    assert jp(truth) == pytest.approx(0.0, abs=1e-12)
    u = np.full(jp.size, 0.4)
    r = jp.residuals(u)
    assert r @ r == pytest.approx(jp(u), rel=1e-9)


def test_loss_is_frame_weighted_mean_of_the_clips():
    _, jp = _block_problem(durations=(1.0, 2.0))  # 31 and 61 frames
    u = np.full(jp.size, 0.3)
    per_clip = jp.losses(u)
    assert jp.weights == pytest.approx([31 / 92, 61 / 92])
    assert jp(u) == pytest.approx(31 / 92 * per_clip[0] + 61 / 92 * per_clip[1])


def test_each_clip_can_have_its_own_local_parameters():
    scene = get_scene("sliding_block")
    obs = [_pixels(scene, {"initial_velocity": v}, 1.0) for v in (1.5, 2.5)]
    jp = JointProblem.build(
        scene,
        obs,
        shared=["friction"],
        local=[["initial_velocity"], ["initial_velocity", TIME_OFFSET]],
        fps=FPS,
        camera=scene.default_camera,
        image_size=(W, H),
    )
    assert jp.size == 4
    assert TIME_OFFSET in jp.clip_params(np.full(4, 0.5), 1)
    assert TIME_OFFSET not in jp.shared_params(np.full(4, 0.5))


def test_mismatched_free_lists_are_rejected():
    scene, jp = _block_problem()
    with pytest.raises(ValueError):
        JointProblem(jp.clips, shared=["initial_velocity"])
    with pytest.raises(ValueError):
        JointProblem.build(scene, [jp.clips[0].observed], shared=["friction"], local=[["initial_velocity"]] * 2,
                           fps=FPS, camera=scene.default_camera, image_size=(W, H))


def test_prefix_shortens_every_clip():
    _, jp = _block_problem(durations=(1.0, 2.0))
    short = jp.prefix(0.5)
    assert [len(p.observed) for p in short.clips] == [16, 30]
    assert short.size == jp.size


def test_identify_joint_recovers_shared_physics_and_each_launch():
    _, jp = _block_problem(noise=0.3)
    fit = identify_joint(jp, single_evals=300, joint_evals=300, seed=0)
    assert fit.physics["friction"] == pytest.approx(0.5, rel=0.01)
    assert [c["initial_velocity"] for c in fit.clips] == pytest.approx([1.5, 2.5], rel=0.01)
    assert np.sqrt(fit.loss / 2) < 0.4  # noise level (0.3 px per coordinate)
    assert set(fit.starts) == {"physics of clip 0", "physics of clip 1"}
