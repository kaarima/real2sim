"""Recorded-clip runner on a synthetic clip folder (numpy-drawn marker, no OpenGL)."""

import json

import numpy as np
import pytest

from real2sim.data import ClipMeta
from real2sim.identify import TIME_OFFSET, Problem
from real2sim.render import project
from real2sim.scenes import get_scene

W, H, FPS = 320, 240, 30
REST = 15  # frames at rest before the push, as the capture guide asks
SUBFRAME = 0.4  # the release happens 0.4 frame after the last rest frame


def _draw_clip(folder, truth, n_motion=31, radius=5):
    """A phone-like clip: the block sits still, then is pushed (between two frames)."""
    from real2sim.tracking import write_video

    scene = get_scene("sliding_block")
    cam = scene.default_camera
    n = REST + n_motion
    offset = -(REST - 1 + SUBFRAME) / FPS  # sim time of the first video frame
    world = Problem(scene, np.zeros((n, 3)), free=[], fps=FPS).predict({**truth, TIME_OFFSET: offset})
    px = project(cam, world, W, H)
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    frames = np.full((n, H, W, 3), 170, np.uint8)
    for f, (u, v) in zip(frames, px):
        f[(xx - u) ** 2 + (yy - v) ** 2 <= radius**2] = (220, 30, 30)
    folder.mkdir(parents=True)
    write_video(frames, folder / "video.mp4", FPS)
    return px


@pytest.fixture
def clip_dir(tmp_path):
    pytest.importorskip("cv2")
    folder = tmp_path / "s1" / "slide_01"
    _draw_clip(folder, {"friction": 0.5, "initial_velocity": 2.4})
    ClipMeta(scene="sliding_block", fps=FPS, free=["friction", "initial_velocity"]).save(folder / "clip.json")
    return folder


def test_run_clip_finds_the_release_and_fits_the_push(clip_dir):
    from real2sim.pipeline import run_clip

    res = run_clip(clip_dir, get_scene("sliding_block").default_camera, max_evals=400)
    assert res.detected and res.release_frame == REST - 1
    assert res.calibration.params["friction"] == pytest.approx(0.5, rel=0.03)
    assert res.calibration.params["initial_velocity"] == pytest.approx(2.4, rel=0.03)
    assert res.time_offset == pytest.approx(-SUBFRAME / FPS, abs=0.15 / FPS)
    assert res.calibration.rmse_px < 1.0


def test_start_frame_in_clip_json_skips_detection(clip_dir):
    """Same clip with the release frame given by hand. A 0.4-frame mismatch between
    the clip's first frame and the release is enough to bias friction by > 5 %;
    with time_offset free (the default) it is fitted away."""
    from real2sim.pipeline import run_clip

    meta = ClipMeta.load(clip_dir / "clip.json")
    meta.start_frame = REST - 1
    meta.save(clip_dir / "clip.json")
    cam = get_scene("sliding_block").default_camera
    rigid = run_clip(clip_dir, cam, max_evals=300, fit_time_offset=False)
    assert not rigid.detected and rigid.release_frame == REST - 1
    assert rigid.time_offset is None
    assert abs(rigid.calibration.params["friction"] / 0.5 - 1) > 0.05
    free = run_clip(clip_dir, cam, max_evals=400)
    assert free.calibration.params["friction"] == pytest.approx(0.5, rel=0.03)


def test_run_session_writes_fit_json_with_the_session_view(clip_dir):
    from real2sim import calib
    from real2sim.pipeline import run_session

    spec = get_scene("sliding_block").default_camera
    f = 0.5 * H / np.tan(np.radians(spec.fovy) / 2)
    ideal = calib.CameraCalibration(K=np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1.0]]), dist=np.zeros(4), image_size=(W, H))
    R_wc = spec.rotation() @ np.diag([1.0, -1.0, -1.0])  # MuJoCo camera axes -> OpenCV axes
    calib._scene_view(ideal, R_wc, spec.pos, 1.0, "cam").save(clip_dir.parent / "view.json")
    [res] = run_session(clip_dir.parent, max_evals=300)
    saved = json.loads((clip_dir / "fit.json").read_text())
    assert saved["params"]["friction"] == pytest.approx(0.5, rel=0.05)
    assert saved["release_frame"] == REST - 1 and saved["rmse_px"] < 1.0
    assert set(saved["interval_2sigma"]) == {"friction", "initial_velocity", TIME_OFFSET}
