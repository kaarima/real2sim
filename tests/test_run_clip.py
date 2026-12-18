"""run_clip on a clip folder: video.mp4 + clip.json + a session view.json. No OpenGL:
the video is a red disk drawn at the simulated, projected positions."""

import numpy as np
import pytest

from real2sim.calib import SceneView
from real2sim.data import ClipMeta
from real2sim.pipeline import forecast_clip, run_clip
from real2sim.render import project
from real2sim.scenes import get_scene
from real2sim.tracking import write_video

W, H, FPS = 320, 240, 30
SUB = 10  # sim samples per video frame


def _disk_video(pixels: np.ndarray, radius: float = 5.0) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    frames = np.full((len(pixels), H, W, 3), 150, np.uint8)
    for f, (u, v) in zip(frames, pixels):
        f[(xx - u) ** 2 + (yy - v) ** 2 <= radius**2] = (230, 25, 25)
    return frames


def _clip_frames(scene, params, rest_frames: float, n: int) -> np.ndarray:
    """Pixels of a clip that starts ``rest_frames`` (fractional) frames before the release."""
    traj = scene.rollout(params, duration=n / FPS, fps=FPS * SUB)
    t = (np.arange(n) - rest_frames) / FPS
    idx = np.clip(np.round(t * FPS * SUB).astype(int), 0, len(traj.pos) - 1)
    return project(scene.default_camera, traj.pos[idx], W, H)


@pytest.fixture
def session(tmp_path):
    pytest.importorskip("cv2")
    scene = get_scene("sliding_block")
    SceneView.ideal(scene.default_camera, (W, H)).save(tmp_path / "view.json")
    folder = tmp_path / "slide_01"
    folder.mkdir()
    px = _clip_frames(scene, {"friction": 0.5, "initial_velocity": 2.4}, rest_frames=12.4, n=48)
    write_video(_disk_video(px), folder / "video.mp4", FPS)
    return tmp_path, folder


def test_run_clip_finds_the_release_and_the_physics(session):
    _, folder = session
    ClipMeta(
        scene="sliding_block", fps=FPS, known={"mass": 1.0}, free=["friction", "initial_velocity"], start_frame=None
    ).save(folder / "clip.json")
    run = run_clip(folder, max_evals=400, restarts=0)
    assert run.auto_start and run.start_frame == 12  # last frame at rest
    assert run.time_offset == pytest.approx(-0.4 / FPS, abs=0.1 / FPS)
    assert run.params["friction"] == pytest.approx(0.5, rel=0.03)
    assert run.params["initial_velocity"] == pytest.approx(2.4, rel=0.03)
    assert run.calibration.rmse_px < 1.0


def test_run_clip_needs_a_view(session):
    root, folder = session
    (root / "view.json").unlink()
    ClipMeta(scene="sliding_block", fps=FPS, free=["friction"], start_frame=None).save(folder / "clip.json")
    with pytest.raises(FileNotFoundError, match="view.json"):
        run_clip(folder)


def test_auto_start_is_valid_metadata(tmp_path):
    meta = ClipMeta(scene="pendulum", fps=60, free=["length"], start_frame=None, end_frame=40)
    meta.save(tmp_path / "clip.json")
    assert ClipMeta.load(tmp_path / "clip.json").start_frame is None


def test_forecast_clip_predicts_another_take(session):
    root, folder = session
    ClipMeta(
        scene="sliding_block", fps=FPS, known={"mass": 1.0}, free=["friction", "initial_velocity"], start_frame=None
    ).save(folder / "clip.json")
    take2 = root / "slide_02"
    take2.mkdir()
    scene = get_scene("sliding_block")
    px = _clip_frames(scene, {"friction": 0.5, "initial_velocity": 1.6}, rest_frames=15.7, n=48)
    write_video(_disk_video(px), take2 / "video.mp4", FPS)
    ClipMeta(scene="sliding_block", fps=FPS, known={"mass": 1.0}, free=["friction"], start_frame=None).save(
        take2 / "clip.json"
    )
    fitted = run_clip(folder, max_evals=400, restarts=0).params
    good = forecast_clip(take2, fitted, max_evals=300)
    bad = forecast_clip(take2, {"friction": 0.25}, max_evals=300)
    assert good.initial["initial_velocity"] == pytest.approx(1.6, rel=0.03)
    assert good.error_future < 1.0
    assert bad.error_future > 5 * good.error_future
