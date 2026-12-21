import colorsys

import numpy as np
import pytest

from real2sim.tracking import ColorSpec, KalmanCV2D, read_video, rgb_to_hsv, track_marker, write_video


def draw_frames(centres, size=(120, 160), radius=4.0, color=(230, 25, 25), distractor=None):
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w] + 0.5
    frames = np.full((len(centres), h, w, 3), 200, np.uint8)
    for f, c in zip(frames, centres):
        if c is not None:
            f[(xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= radius**2] = color
        if distractor is not None:
            f[(xx - distractor[0]) ** 2 + (yy - distractor[1]) ** 2 <= radius**2] = color
    return frames


def test_rgb_to_hsv_matches_colorsys():
    rng = np.random.default_rng(0)
    px = rng.integers(0, 256, size=(200, 3))
    ours = rgb_to_hsv(px.astype(np.uint8))
    for p, o in zip(px, ours):
        h, s, v = colorsys.rgb_to_hsv(*(p / 255.0))
        if s > 0:
            assert o[0] == pytest.approx(360 * h % 360, abs=1e-6)
        assert o[1] == pytest.approx(s) and o[2] == pytest.approx(v)


def test_red_mask_wraps_around_hue_zero():
    img = np.array([[[255, 0, 20], [255, 20, 0], [0, 255, 0], [128, 128, 128]]], np.uint8)
    assert ColorSpec().mask(img).tolist() == [[True, True, False, False]]
    assert ColorSpec(hue=120).mask(img).tolist() == [[False, False, True, False]]


def test_kalman_follows_constant_velocity():
    kf = KalmanCV2D(dt=0.1, accel_std=1.0, meas_std=0.5)
    for k in range(30):
        if kf.x is not None:
            kf.predict()
        kf.update(np.array([10 + 3.0 * k, 5 - 1.0 * k]))
    assert kf.x[2:] == pytest.approx([30.0, -10.0], rel=0.02)


def test_tracks_moving_dot_with_subpixel_accuracy_and_bridges_occlusion():
    t = np.arange(40) / 30
    centres = [(20 + 90 * s, 30 + 50 * s**2) for s in t]
    shown = [c if not 15 <= i < 19 else None for i, c in enumerate(centres)]
    tr = track_marker(draw_frames(shown, radius=4.5), fps=30)
    truth = np.array(centres)
    ok = tr.found
    assert ok.sum() == 36 and not ok[15:19].any()
    assert np.abs(tr.raw[ok] - truth[ok]).max() < 0.5
    # filter predicts through the gap
    assert np.linalg.norm(tr.filtered[18] - truth[18]) < 3.0


def test_gate_ignores_a_static_distractor_once_locked():
    t = np.arange(30) / 30
    centres = [(20 + 60 * s, 60.0) for s in t]
    frames = draw_frames(centres, distractor=(140, 20))
    # first frame: no distractor, so the track locks onto the moving dot
    frames[0] = draw_frames(centres[:1])[0]
    tr = track_marker(frames, fps=30, gate=15)
    assert np.abs(tr.raw - np.array(centres)).max() < 0.5


def test_video_roundtrip(tmp_path):
    pytest.importorskip("cv2")
    frames = draw_frames([(30 + 2 * i, 40) for i in range(10)])
    path = tmp_path / "v.mp4"
    write_video(frames, path, fps=30)
    back, fps = read_video(path)
    assert back.shape == frames.shape and fps == pytest.approx(30)
    tr = track_marker(back, fps)
    assert np.abs(tr.raw[:, 0] - (30 + 2 * np.arange(10))).max() < 1.0


def test_detect_motion_start_on_a_dropped_pendulum_with_rest_frames():
    from real2sim.identify import TIME_OFFSET, Problem, identify
    from real2sim.render import project
    from real2sim.scenes import get_scene
    from real2sim.tracking import detect_motion_start

    scene = get_scene("pendulum")
    cam = scene.default_camera
    truth = {"length": 0.42, "initial_angle": 1.1}
    rate, fps = 600, 30
    fine = scene.rollout(truth, duration=2.0, fps=rate).pos
    # 12 frames at rest, then the release happens 0.35 frame after frame 11
    rest_n, lag = 12, 7  # 7/600 s = 0.35 frame
    t_idx = np.r_[np.zeros(rest_n, int), (np.arange(1, 50) * (rate // fps) - lag)]
    pix = project(cam, fine[t_idx], 640, 480) + np.random.default_rng(0).normal(0, 0.25, size=(len(t_idx), 2))
    start = detect_motion_start(pix)
    assert start in (rest_n - 1, rest_n)
    problem = Problem(scene, pix[start:], free=list(truth) + [TIME_OFFSET], fps=fps, camera=cam, max_offset_frames=1.5)
    res = identify(problem, seed=0, max_evals=600)
    assert res.estimate["length"] == pytest.approx(0.42, rel=0.005)
    # frame ``start`` is at sim time (start - 11 - 0.35) frames: negative = before the release
    assert res.estimate[TIME_OFFSET] * fps == pytest.approx(start - (rest_n - 1) - 0.35, abs=0.1)


def test_detect_motion_start_raises_without_motion():
    from real2sim.tracking import detect_motion_start

    still = np.full((30, 2), 100.0) + np.random.default_rng(1).normal(0, 0.2, size=(30, 2))
    with pytest.raises(ValueError):
        detect_motion_start(still)


def test_downscale_averages_blocks_and_keeps_the_corner_as_origin():
    from real2sim.tracking import downscale

    img = np.zeros((7, 9, 3), np.uint8)
    img[2:4, 4:6] = 200  # one 2x2 block of the small image
    small = downscale(img, 2)
    assert small.shape == (3, 4, 3)
    assert small[1, 2].tolist() == [200, 200, 200] and small.sum() == 3 * 200
    assert downscale(img, 1) is img


def test_track_in_a_downscaled_video_maps_back_to_full_size_pixels():
    t = np.arange(30) / 30
    centres = [(30 + 80 * s, 25 + 40 * s**2) for s in t]
    frames = draw_frames(centres, radius=6.0)
    from real2sim.tracking import downscale

    small = np.stack([downscale(f, 2) for f in frames])
    tr = track_marker(small, fps=30, min_area=2).scaled(2)
    assert tr.found.all()
    assert np.abs(tr.raw - np.array(centres)).max() < 0.5
    assert tr.area.mean() == pytest.approx(np.pi * 6.0**2, rel=0.15)


def test_choose_factor_keeps_frames_within_the_budget():
    from real2sim.tracking import choose_factor

    assert choose_factor(90, 1920, 1080, budget=1.5e9) == 1  # 3 s at 30 fps
    f = choose_factor(1200, 1920, 1080, budget=1.5e9)  # 10 s at 120 fps
    assert f == 3 and 1200 * (1080 // f) * (1920 // f) * 3 <= 1.5e9
    assert choose_factor(1200, 1920, 1080, budget=1.5e9 * 100) == 1


def test_read_video_shrinks_while_reading_and_reports_the_header(tmp_path):
    from real2sim.tracking import video_info

    frames = np.zeros((12, 64, 96, 3), np.uint8)
    frames[:, 20:40, 30:60] = (255, 255, 255)
    path = tmp_path / "v.mp4"
    write_video(frames, path, fps=30)
    n, w, h, fps = video_info(path)
    assert (n, w, h) == (12, 96, 64) and fps == pytest.approx(30)
    small, _ = read_video(path, factor=4)
    assert small.shape == (12, 16, 24, 3)
    assert small[:, 6:9, 9:14].mean() > 240 and small[:, :4].mean() < 15
    assert len(read_video(path, max_frames=5, factor=2)[0]) == 5
