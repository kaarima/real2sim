import json

import numpy as np
import pytest

from real2sim.data import ClipMeta, find_clips
from real2sim.tracking import write_video


def test_roundtrip_and_discovery(tmp_path):
    meta = ClipMeta(scene="bouncing_ball", fps=120, known={"mass": 0.057}, free=["restitution"], start_frame=2)
    clip_dir = tmp_path / "s1" / "drop_01"
    clip_dir.mkdir(parents=True)
    meta.save(clip_dir / "clip.json")
    assert ClipMeta.load(clip_dir / "clip.json") == meta
    clips = find_clips(tmp_path)
    assert [c.path for c in clips] == [clip_dir]
    assert clips[0].meta.color.hue == 0.0


def test_frames_are_trimmed_to_start_frame(tmp_path):
    pytest.importorskip("cv2")
    clip_dir = tmp_path / "c"
    clip_dir.mkdir()
    ClipMeta(scene="sliding_block", fps=30, free=["friction"], start_frame=3, end_frame=8).save(clip_dir / "clip.json")
    write_video(np.zeros((10, 32, 48, 3), np.uint8), clip_dir / "video.mp4", fps=30)
    clip = find_clips(tmp_path)[0]
    frames, fps, factor = clip.frames()
    assert frames.shape[0] == 5 and fps == 30 and factor == 1


def test_downscale_must_be_a_whole_number(tmp_path):
    with pytest.raises(ValueError, match="downscale"):
        ClipMeta(scene="sliding_block", fps=30, free=["friction"], downscale=0).save(tmp_path / "clip.json")
    ClipMeta(scene="sliding_block", fps=30, free=["friction"], downscale=2).save(tmp_path / "clip.json")
    assert ClipMeta.load(tmp_path / "clip.json").downscale == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"scene": "nope", "fps": 30, "free": ["x"]},
        {"scene": "pendulum", "fps": 30, "free": ["masss"]},
        {"scene": "pendulum", "fps": 30, "free": ["mass"], "known": {"mass": 1}},
        {"scene": "pendulum", "fps": 30, "free": []},
        {"scene": "pendulum", "fps": 0, "free": ["mass"]},
        {"scene": "pendulum", "fps": 30, "free": ["mass"], "start_frame": 5, "end_frame": 5},
        {"scene": "pendulum", "fps": 30, "free": ["mass"], "marker": {"colour": 1}},
        {"scene": "pendulum", "fps": 30, "free": ["mass"], "typo_key": 1},
        {"scene": "pendulum", "fps": 30, "free": ["mass"], "tracker": "optical_flow"},
        {"scene": "pendulum", "fps": 30, "free": ["mass"], "tracker": "appearance"},
        {"scene": "pendulum", "fps": 30, "free": ["mass"], "target": "center"},
    ],
)
def test_invalid_metadata_is_rejected(tmp_path, bad):
    p = tmp_path / "clip.json"
    p.write_text(json.dumps(bad))
    with pytest.raises((ValueError, KeyError, TypeError)):
        ClipMeta.load(p)


def test_tracker_defaults_follow_the_point():
    meta = ClipMeta(scene="pendulum", fps=30, free=["mass"])
    assert meta.tracker_name == "marker"
    assert ClipMeta(scene="pendulum", fps=30, free=["mass"], point=[10, 20]).tracker_name == "appearance"
    assert ClipMeta(scene="pendulum", fps=30, free=["mass"], tracker="background").tracker_name == "background"


def test_a_rolling_can_may_track_its_centre(tmp_path):
    meta = ClipMeta(scene="rolling_cylinder", fps=30, free=["rolling_friction"], tracker="background", target="center")
    meta.save(tmp_path / "clip.json")
    assert ClipMeta.load(tmp_path / "clip.json").target == "center"
    assert ClipMeta(scene="pendulum", fps=30, free=["mass"]).target is None
