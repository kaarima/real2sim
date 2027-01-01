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


def _draw_clip(folder, truth, n_motion=31, radius=5, repeat=None):
    """A phone-like clip: the block sits still, then is pushed (between two frames).
    ``repeat``: a frame the phone filled with a copy of the one before."""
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
    if repeat is not None:
        frames[repeat] = frames[repeat - 1]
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


def _session_view(folder):
    from real2sim import calib

    spec = get_scene("sliding_block").default_camera
    f = 0.5 * H / np.tan(np.radians(spec.fovy) / 2)
    ideal = calib.CameraCalibration(K=np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1.0]]), dist=np.zeros(4), image_size=(W, H))
    R_wc = spec.rotation() @ np.diag([1.0, -1.0, -1.0])
    calib._scene_view(ideal, R_wc, spec.pos, 1.0, "cam").save(folder / "view.json")


@pytest.fixture
def two_pushes(tmp_path):
    """Two clips of one block (friction 0.5), pushed at 1.6 and 2.6 m/s, plus one clip of
    another block that names no object."""
    pytest.importorskip("cv2")
    session = tmp_path / "s2"
    for name, v, obj in [("slide_01", 1.6, "wood_block"), ("slide_02", 2.6, "wood_block"), ("other", 2.0, None)]:
        _draw_clip(session / name, {"friction": 0.5 if obj else 0.25, "initial_velocity": v})
        meta = ClipMeta(scene="sliding_block", fps=FPS, free=["friction", "initial_velocity"], object=obj)
        meta.save(session / name / "clip.json")
    _session_view(session)
    return session


def test_run_session_joint_fits_one_friction_per_object(two_pushes):
    """Clips naming the same object share one friction; each keeps its own push.
    A clip with no object is fitted alone."""
    from real2sim.pipeline import ClipFit, ObjectFit, run_session

    results = run_session(two_pushes, joint=True, restarts=0)
    assert sorted(type(r).__name__ for r in results) == ["ClipFit", "ObjectFit"]
    alone = next(r for r in results if isinstance(r, ClipFit))
    assert alone.calibration.params["friction"] == pytest.approx(0.25, rel=0.05)

    obj = next(r for r in results if isinstance(r, ObjectFit))
    assert obj.problem.shared == ["friction"]
    assert obj.physics["friction"] == pytest.approx(0.5, rel=0.03)
    assert obj.clip_params(0)["initial_velocity"] == pytest.approx(1.6, rel=0.03)
    assert obj.clip_params(1)["initial_velocity"] == pytest.approx(2.6, rel=0.03)
    assert max(obj.rmse_px(0), obj.rmse_px(1)) < 1.0
    assert obj.release_frames == [REST - 1, REST - 1]

    a = json.loads((two_pushes / "slide_01" / "fit.json").read_text())
    b = json.loads((two_pushes / "slide_02" / "fit.json").read_text())
    assert a["object"] == b["object"] == "wood_block"
    assert a["params"]["friction"] == b["params"]["friction"]  # one value for the object
    assert a["params"]["initial_velocity"] != b["params"]["initial_velocity"]
    assert set(a["interval_2sigma"]) == {"friction", "initial_velocity", TIME_OFFSET}


def test_run_object_rejects_mixed_scenes(two_pushes, tmp_path):
    from real2sim.pipeline import run_object

    folder = tmp_path / "ball"
    folder.mkdir()
    ClipMeta(scene="bouncing_ball", fps=FPS, free=["restitution"]).save(folder / "clip.json")
    (folder / "video.mp4").write_bytes(b"")
    with pytest.raises(ValueError, match="share a scene"):
        run_object([two_pushes / "slide_01", folder], get_scene("sliding_block").default_camera)


def test_run_clip_with_a_clicked_point_needs_no_marker(tmp_path):
    """A gray clip of a textured block (no colour at all): ``point`` in clip.json makes
    the runner follow the block by its learned appearance, then fit as usual."""
    pytest.importorskip("cv2")
    from real2sim.pipeline import run_clip
    from real2sim.tracking import write_video

    scene = get_scene("sliding_block")
    truth = {"friction": 0.5, "initial_velocity": 2.4}
    n = REST + 31
    offset = -(REST - 1 + SUBFRAME) / FPS
    world = Problem(scene, np.zeros((n, 3)), free=[], fps=FPS).predict({**truth, TIME_OFFSET: offset})
    px = project(scene.default_camera, world, W, H)
    rng = np.random.default_rng(0)
    bg = np.kron(rng.uniform(60, 140, (H // 8, W // 8)), np.ones((8, 8)))
    tex = np.kron(rng.uniform(0, 255, (6, 6)), np.ones((4, 4)))  # a 24 px textured block
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    frames = np.empty((n, H, W, 3), np.uint8)
    for i, (u, v) in enumerate(px):
        img = bg.copy()
        lx, ly = xx - (u - 12), yy - (v - 12)
        m = (lx >= 0) & (lx < 24) & (ly >= 0) & (ly < 24)
        img[m] = tex[ly[m].astype(int), lx[m].astype(int)]
        frames[i] = img[..., None]
    folder = tmp_path / "s" / "book_01"
    folder.mkdir(parents=True)
    write_video(frames, folder / "video.mp4", FPS)
    meta = ClipMeta(scene="sliding_block", fps=FPS, free=["friction", "initial_velocity"], point=list(px[0]))
    meta.save(folder / "clip.json")
    assert ClipMeta.load(folder / "clip.json").point == pytest.approx(list(px[0]))

    res = run_clip(folder, scene.default_camera, max_evals=400)
    assert res.detected and res.release_frame == REST - 1
    assert res.calibration.params["friction"] == pytest.approx(0.5, rel=0.03)
    assert res.calibration.params["initial_velocity"] == pytest.approx(2.4, rel=0.03)


def test_run_clip_tracks_a_plain_object_by_background_subtraction(tmp_path):
    """A plain grey puck (no marker colour, no texture) on a textured table, filmed from a
    tripod; it stops and then sits still for most of the clip. ``"tracker": "background"``
    follows it without a click and the fit gets the push back."""
    pytest.importorskip("cv2")
    from real2sim.pipeline import run_clip
    from real2sim.tracking import write_video

    scene = get_scene("sliding_block")
    truth = {"friction": 0.5, "initial_velocity": 2.4}
    n = REST + 31 + 40  # 40 more frames at rest after it stopped
    offset = -(REST - 1 + SUBFRAME) / FPS
    world = Problem(scene, np.zeros((n, 3)), free=[], fps=FPS).predict({**truth, TIME_OFFSET: offset})
    px = project(scene.default_camera, world, W, H)
    rng = np.random.default_rng(0)
    table = np.kron(rng.uniform(110, 160, (H // 8, W // 8)), np.ones((8, 8)))[..., None] * [1.0, 0.9, 0.75]
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    frames = np.empty((n, H, W, 3), np.uint8)
    for i, (u, v) in enumerate(px):
        img = table.copy()
        img[(xx - u) ** 2 + (yy - v) ** 2 <= 6**2] = (60, 70, 90)
        frames[i] = np.clip(img + rng.normal(0, 2, img.shape), 0, 255)
    folder = tmp_path / "s" / "puck_01"
    folder.mkdir(parents=True)
    write_video(frames, folder / "video.mp4", FPS)
    ClipMeta(scene="sliding_block", fps=FPS, free=["friction", "initial_velocity"], tracker="background").save(
        folder / "clip.json"
    )
    res = run_clip(folder, scene.default_camera, max_evals=400)
    assert res.detected and res.release_frame == REST - 1
    assert res.calibration.params["friction"] == pytest.approx(0.5, rel=0.03)
    assert res.calibration.params["initial_velocity"] == pytest.approx(2.4, rel=0.03)


def test_downscaled_clip_gives_the_same_fit_in_full_size_pixels(tmp_path):
    """clip.json's ``downscale`` shrinks the frames while reading; the track is scaled
    back, so the fit sees full-size pixels and matches the camera's image size."""
    pytest.importorskip("cv2")
    from real2sim.pipeline import run_clip

    folder = tmp_path / "s1" / "slide_small"
    _draw_clip(folder, {"friction": 0.5, "initial_velocity": 2.4}, radius=7)
    ClipMeta(scene="sliding_block", fps=FPS, free=["friction", "initial_velocity"], downscale=2).save(
        folder / "clip.json"
    )
    res = run_clip(folder, get_scene("sliding_block").default_camera, max_evals=400)
    assert res.detected and res.release_frame == REST - 1
    assert res.calibration.params["friction"] == pytest.approx(0.5, rel=0.03)
    assert res.calibration.rmse_px < 1.0


def test_run_clip_fits_a_plain_can_from_its_centre(tmp_path):
    """A plain can (no marker) filmed from a tripod: background subtraction follows the
    middle of its silhouette, ``"target": "center"`` makes the fit compare that with the
    can's axis in the sim, and the rolling resistance comes back."""
    pytest.importorskip("cv2")
    from real2sim.pipeline import run_clip
    from real2sim.tracking import write_video

    scene = get_scene("rolling_cylinder")
    cam = scene.default_camera
    truth = {"rolling_friction": 0.005, "initial_velocity": 1.4}
    n = REST + 61
    offset = -(REST - 1 + SUBFRAME) / FPS
    world = Problem(scene, np.zeros((n, 3)), free=[], fps=FPS, target="center").predict({**truth, TIME_OFFSET: offset})
    px = project(cam, world, W, H)
    rng = np.random.default_rng(1)
    floor = np.kron(rng.uniform(120, 170, (H // 8, W // 8)), np.ones((8, 8)))[..., None] * [1.0, 1.0, 0.95]
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    frames = np.empty((n, H, W, 3), np.uint8)
    for i, (u, v) in enumerate(px):
        img = floor.copy()
        img[(xx - u) ** 2 / 8**2 + (yy - v) ** 2 / 7**2 <= 1] = (50, 70, 110)  # the end cap, seen a bit from above
        frames[i] = np.clip(img + rng.normal(0, 2, img.shape), 0, 255)
    folder = tmp_path / "s" / "roll_01"
    folder.mkdir(parents=True)
    write_video(frames, folder / "video.mp4", FPS)
    meta = ClipMeta(
        scene="rolling_cylinder", fps=FPS, free=list(truth), tracker="background", target="center"
    )
    meta.save(folder / "clip.json")
    res = run_clip(folder, cam, max_evals=400)
    assert res.detected and res.release_frame == REST - 1
    assert res.calibration.problem.target == "center"
    assert res.calibration.params["rolling_friction"] == pytest.approx(0.005, rel=0.05)
    assert res.calibration.params["initial_velocity"] == pytest.approx(1.4, rel=0.02)


def test_clip_times_only_for_uneven_frames_and_at_the_clip_json_rate():
    from real2sim.pipeline import clip_times

    even = 3.0 + np.arange(20) / 30
    assert clip_times(even, 30) is None
    gap = np.delete(even, [8, 9])  # the phone dropped 2 frames
    assert clip_times(gap, 30) == pytest.approx(np.delete(np.arange(20), [8, 9]) / 30)
    # slow motion: filmed at 240 fps, the file plays at 30
    assert clip_times(gap, 240) == pytest.approx(np.delete(np.arange(20), [8, 9]) / 240)
    assert clip_times(np.r_[even[:5], even[4:]], 30) is None  # stamps that don't increase


def test_run_clip_fits_a_clip_with_dropped_frames_by_its_time_stamps(tmp_path):
    import shutil
    import subprocess

    pytest.importorskip("cv2")
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg to write a file with a gap in its time stamps")
    from real2sim.pipeline import run_clip

    folder = tmp_path / "slide_01"
    _draw_clip(tmp_path / "even", {"friction": 0.5, "initial_velocity": 2.4})
    folder.mkdir()
    subprocess.run(  # drop 3 frames early in the slide
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(tmp_path / "even" / "video.mp4"),
         "-vf", f"select='not(between(n,{REST + 3},{REST + 5}))'", "-fps_mode", "vfr", "-q:v", "2",
         str(folder / "video.mp4")],
        check=True,
    )
    ClipMeta(scene="sliding_block", fps=FPS, free=["friction", "initial_velocity"]).save(folder / "clip.json")
    res = run_clip(folder, get_scene("sliding_block").default_camera, max_evals=400)
    assert res.to_dict()["uneven_frames"]
    assert res.calibration.params["friction"] == pytest.approx(0.5, rel=0.03)
    assert res.calibration.params["initial_velocity"] == pytest.approx(2.4, rel=0.03)


def test_run_clip_leaves_out_a_frame_the_phone_repeated(tmp_path):
    pytest.importorskip("cv2")
    from real2sim.pipeline import run_clip

    folder = tmp_path / "slide_01"
    _draw_clip(folder, {"friction": 0.5, "initial_velocity": 2.4}, repeat=REST + 4)
    ClipMeta(scene="sliding_block", fps=FPS, free=["friction", "initial_velocity"]).save(folder / "clip.json")
    res = run_clip(folder, get_scene("sliding_block").default_camera, max_evals=400)
    raw = res.calibration.track.raw
    assert np.isnan(raw[REST + 4 - res.release_frame]).all()
    assert np.isfinite(np.delete(raw, REST + 4 - res.release_frame, axis=0)).all()
    assert res.calibration.params["friction"] == pytest.approx(0.5, rel=0.03)
    assert res.calibration.rmse_px < 1.0


@pytest.fixture
def three_pushes(tmp_path):
    """Three clips of one block (friction 0.5), pushed at 1.6, 2.6 and 2.1 m/s."""
    pytest.importorskip("cv2")
    session = tmp_path / "s3"
    for name, v in [("slide_01", 1.6), ("slide_02", 2.6), ("slide_03", 2.1)]:
        _draw_clip(session / name, {"friction": 0.5, "initial_velocity": v})
        meta = ClipMeta(scene="sliding_block", fps=FPS, free=["friction", "initial_velocity"], object="wood_block")
        meta.save(session / name / "clip.json")
    _session_view(session)
    return session


def test_run_heldout_predicts_a_third_push_from_two(three_pushes):
    """Friction from two pushes predicts the third, whose push speed is fitted on its
    first quarter only; the default friction does much worse on the rest."""
    from real2sim.calib import SceneView
    from real2sim.pipeline import run_heldout

    view = SceneView.load(three_pushes / "view.json")
    res = run_heldout([three_pushes / "slide_01", three_pushes / "slide_02"], three_pushes / "slide_03", view, restarts=0)
    d = res.to_dict()
    assert d["calibrated_on"] == ["slide_01", "slide_02"]
    assert d["physics"]["friction"] == pytest.approx(0.5, rel=0.03)
    assert d["start"]["initial_velocity"] == pytest.approx(2.1, rel=0.05)
    assert d["release_frame"] == REST - 1
    assert d["rmse_future_px"] < 1.5
    assert d["default_rmse_future_px"] > 5 * d["rmse_future_px"]
    json.dumps(d)  # fit for heldout.json


def test_run_heldout_refuses_to_predict_a_clip_it_was_calibrated_on(three_pushes):
    from real2sim.calib import SceneView
    from real2sim.pipeline import run_heldout

    view = SceneView.load(three_pushes / "view.json")
    with pytest.raises(ValueError, match="among the clips"):
        run_heldout([three_pushes / "slide_01", three_pushes / "slide_02"], three_pushes / "slide_02", view, restarts=0, max_evals=50)


def test_heldout_session_predicts_each_clip_from_the_others(three_pushes, tmp_path):
    """Each of the three pushes is predicted from the other two; an object with fewer
    clips than ``min_clips`` is skipped."""
    from real2sim.pipeline import heldout_session

    _draw_clip(three_pushes / "lone", {"friction": 0.25, "initial_velocity": 2.0})
    ClipMeta(scene="sliding_block", fps=FPS, free=["friction", "initial_velocity"], object="felt_block").save(three_pushes / "lone" / "clip.json")
    results = heldout_session(three_pushes, restarts=0)
    assert sorted(r.clip.path.name for r in results) == ["slide_01", "slide_02", "slide_03"]
    assert not (three_pushes / "lone" / "heldout.json").exists()
    for name in ["slide_01", "slide_02", "slide_03"]:
        d = json.loads((three_pushes / name / "heldout.json").read_text())
        assert name not in d["calibrated_on"] and len(d["calibrated_on"]) == 2
        assert d["rmse_future_px"] < 1.5 < d["default_rmse_future_px"]
    with pytest.raises(ValueError, match="at least one other"):
        heldout_session(three_pushes, min_clips=1)


def _arm_command(n=61):
    """A command log as an arm tool writes it: a clock that doesn't start at 0, degrees."""
    t = 100.0 + np.arange(n) / 30.0
    s = t - t[0]
    q1 = 20.0 + 35.0 * np.sin(2 * np.pi * 0.7 * s)
    q2 = -30.0 + 20.0 * (1 - np.cos(2 * np.pi * 0.9 * s))
    return t, np.stack([q1, q2], axis=1)


def test_run_clip_fits_an_arm_take_that_follows_its_own_command(tmp_path):
    pytest.importorskip("cv2")
    from real2sim.pipeline import run_clip
    from real2sim.scenes import TwoLinkArm
    from real2sim.tracking import write_video

    t, q_deg = _arm_command()
    truth = {"kp": 30.0, "damping": 0.15}
    known = {"mass1": 0.5, "mass2": 0.3, "link1": 0.28, "link2": 0.33}
    scene = TwoLinkArm.with_command(t, np.radians(q_deg))
    cam = scene.default_camera
    n = REST + 60
    offset = -(REST - 1 + SUBFRAME) / FPS
    world = Problem(scene, np.zeros((n, 3)), free=[], fps=FPS).predict({**truth, **known, TIME_OFFSET: offset})
    px = project(cam, world, W, H)
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    frames = np.full((n, H, W, 3), 170, np.uint8)
    for f, (u, v) in zip(frames, px):
        f[(xx - u) ** 2 + (yy - v) ** 2 <= 25] = (220, 30, 30)
    folder = tmp_path / "arm_01"
    folder.mkdir()
    write_video(frames, folder / "video.mp4", FPS)
    rows = "\n".join(f"{a:.4f},{b:.4f},{c:.4f}" for a, b, c in zip(t, *q_deg.T))
    (folder / "command.csv").write_text("t,q1_deg,q2_deg\n" + rows + "\n")
    ClipMeta(scene="two_link_arm", fps=FPS, known=known, free=["kp", "damping"], command="command.csv").save(
        folder / "clip.json"
    )

    res = run_clip(folder, cam, max_evals=300)
    assert res.detected and res.release_frame == REST - 1
    assert res.calibration.params["kp"] == pytest.approx(30.0, rel=0.05)
    assert res.calibration.params["damping"] == pytest.approx(0.15, rel=0.1)
    assert res.time_offset == pytest.approx(-SUBFRAME / FPS, abs=0.15 / FPS)
    assert res.calibration.rmse_px < 1.0
