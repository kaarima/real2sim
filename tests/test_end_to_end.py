"""Synthetic end-to-end: render with known parameters -> track -> identify -> compare."""

import numpy as np
import pytest

from real2sim.pipeline import calibrate_from_frames
from real2sim.render import synthetic_video
from real2sim.scenes import get_scene
from test_render import needs_gl


@needs_gl
def test_render_track_identify_sliding_block():
    scene = get_scene("sliding_block")
    truth = {"friction": 0.5, "initial_velocity": 2.4}
    frames, traj, pixels = synthetic_video(scene, truth, duration=1.0, fps=30, width=320, height=240)
    cal = calibrate_from_frames(
        frames, 30, scene, scene.default_camera, free=list(truth), max_evals=300, restarts=0
    )
    assert cal.track.found.all()
    assert np.abs(cal.track.raw - pixels).max() < 1.5  # tracker vs. true projection, px
    assert cal.params["friction"] == pytest.approx(0.5, rel=0.03)
    assert cal.params["initial_velocity"] == pytest.approx(2.4, rel=0.03)
    lo, hi = cal.posterior.interval("friction", k=3)
    assert lo <= 0.5 <= hi
    assert cal.rmse_px < 1.5


def test_phone_like_camera_with_board_calibration():
    """A rolled phone camera with lens distortion: map pixels through a SceneView
    found from a rendered checkerboard, then identify. No OpenGL needed."""
    pytest.importorskip("cv2")
    from real2sim import calib
    from real2sim.pipeline import calibrate_from_track
    from real2sim.tracking import Track
    from test_calib import DIST_TRUE, K_TRUE, SIZE, _rolled_camera, _video_pixels

    scene = get_scene("sliding_block")
    truth = {"friction": 0.5, "initial_velocity": 2.4}
    spec = scene.default_camera
    R_wc, pos = _rolled_camera(spec, 3.0), np.asarray(spec.pos)
    phone = calib.CameraCalibration(K=K_TRUE, dist=DIST_TRUE, image_size=SIZE)

    pattern, square = (9, 6), 0.03
    R_wb, p_wb = calib.upright_board(top_left=(0.15, 0.28))
    img = calib.render_checkerboard(phone, R_wc.T @ R_wb, R_wc.T @ (p_wb - pos), pattern, square)
    R, t, _ = phone.board_pose(calib.board_points(pattern, square), calib.detect_corners(img, pattern))
    view = calib.view_from_board(phone, R, t, (R_wb, p_wb))

    traj = scene.rollout(truth, duration=1.0, fps=30)
    rng = np.random.default_rng(0)
    px = _video_pixels(R_wc, pos, K_TRUE, DIST_TRUE, traj.pos) + rng.normal(0, 0.3, size=(len(traj.t), 2))
    track = Track(raw=px, filtered=px, area=np.full(len(px), 50))
    cal = calibrate_from_track(track, 30, scene, view, free=list(truth), image_size=SIZE, max_evals=300, restarts=0)
    assert cal.params["friction"] == pytest.approx(0.5, rel=0.03)
    assert cal.params["initial_velocity"] == pytest.approx(2.4, rel=0.03)
    assert cal.rmse_px < 1.0
