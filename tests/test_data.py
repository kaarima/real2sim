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


@pytest.mark.parametrize(
    "text, words",
    [
        ('{"scene": "pendulum", "fps": 30, "free": ["mass"],}', "line 1"),
        ('["pendulum"]', "one JSON object"),
        ('{"fps": 30, "free": ["mass"]}', "missing ['scene']"),
        ('{"scene": "pendulm", "fps": 30, "free": ["mass"]}', "unknown scene"),
        ('{"scene": "pendulum", "fps": 30, "free": ["mass"], "marker": {"colour": 1}}', "colour"),
    ],
)
def test_clip_json_errors_name_the_file(tmp_path, text, words):
    p = tmp_path / "drop_02" / "clip.json"
    p.parent.mkdir()
    p.write_text(text)
    with pytest.raises(ValueError) as err:
        ClipMeta.load(p)
    assert str(err.value).startswith(str(p)) and words in str(err.value)


def test_missing_video_names_what_is_there(tmp_path):
    from real2sim.data import Clip

    ClipMeta(scene="sliding_block", fps=30, free=["friction"]).save(tmp_path / "clip.json")
    with pytest.raises(FileNotFoundError, match="copy the take there"):
        Clip.open(tmp_path).read_factor()
    (tmp_path / "IMG_1234.MOV").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="found IMG_1234.MOV: rename it"):
        Clip.open(tmp_path).frames()


def test_check_session_reports_a_broken_clip_and_goes_on(tmp_path, capsys, monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "check_session", Path(__file__).parents[1] / "experiments" / "check_session.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("drop_01", "drop_02"):
        (tmp_path / name).mkdir()
    (tmp_path / "drop_01" / "clip.json").write_text('{"scene": "bouncing_ball", "fps": 120,}')
    ClipMeta(scene="bouncing_ball", fps=120, free=["restitution"]).save(tmp_path / "drop_02" / "clip.json")
    monkeypatch.setattr(sys, "argv", ["check_session.py", str(tmp_path)])
    mod.main()
    out = capsys.readouterr().out
    assert "== drop_01\n   can't check:" in out and "not valid JSON" in out
    assert "== drop_02\n   can't check:" in out and "no video.mp4" in out
    assert "0 of 2 clips OK" in out
