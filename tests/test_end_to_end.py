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
