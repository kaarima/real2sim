import numpy as np
import pytest

from real2sim.check import check_track, overlay, phase_shift, to_gray
from real2sim.tracking import track_marker

H, W, FPS = 120, 160, 30.0


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    return np.kron(rng.uniform(60, 200, (H // 8, W // 8)), np.ones((8, 8)))


def _shift(img, du, dv):
    """Sub-pixel translation by Fourier phase (periodic), for a known camera move."""
    f = np.fft.fft2(img)
    ky = np.fft.fftfreq(img.shape[0])[:, None]
    kx = np.fft.fftfreq(img.shape[1])[None, :]
    return np.real(np.fft.ifft2(f * np.exp(-2j * np.pi * (kx * du + ky * dv))))


def test_phase_shift_finds_a_sub_pixel_camera_move():
    a = _scene()
    assert phase_shift(a, _shift(a, 2.3, -1.6)) == pytest.approx([2.3, -1.6], abs=0.15)
    assert phase_shift(a, a) == pytest.approx([0, 0], abs=1e-6)


def _clip(rest=20, n=30, drift=0.0, gain=1.0, start_u=40.0):
    """Red dot at rest for ``rest`` frames, then moving right; the whole scene can drift
    (phone moving) or brighten (auto exposure)."""
    bg = _scene()
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    frames = []
    for i in range(rest + n):
        t = max(0, i - rest + 1)
        f = i / (rest + n - 1)
        img = _shift(bg, drift * f, 0.0) * (1 + (gain - 1) * f)
        img = np.repeat(np.clip(img, 0, 255)[..., None], 3, -1)
        u = start_u + 3.0 * t
        img[(xx - u) ** 2 + (yy - 60) ** 2 <= 16] = (220, 30, 30)
        frames.append(img.astype(np.uint8))
    return np.array(frames)


def _report(frames, **kw):
    return check_track(frames, FPS, track_marker(frames, FPS), **kw)


def test_a_good_clip_has_no_warnings():
    frames = _clip()
    rep = _report(frames)
    assert rep.ok, rep.warnings
    assert rep.release_frame == 19 and rep.rest_s == pytest.approx(19 / FPS)
    assert rep.camera_shift_px < 0.2 and abs(rep.brightness_change) < 0.01
    assert "OK" in rep.summary()
    img = overlay(frames, track_marker(frames, FPS), rep)
    assert img.size == (W, H)


@pytest.mark.parametrize(
    "kw, needle",
    [
        ({"rest": 6}, "at rest"),
        ({"drift": 3.0}, "phone moved"),
        ({"gain": 1.3}, "brightness"),
        ({"n": 50}, "edge of the image"),
    ],
)
def test_capture_mistakes_are_reported(kw, needle):
    rep = _report(_clip(**kw))
    assert any(needle in w for w in rep.warnings), rep.warnings


def test_slow_motion_frame_rate_mismatch_is_reported():
    rep = _report(_clip(), file_fps=30.0 * 8)
    assert any("fps" in w for w in rep.warnings)
    assert to_gray(np.zeros((2, 2, 3))).shape == (2, 2)


def test_a_lost_object_is_reported():
    frames = _clip()
    frames[30:] = frames[30:].copy()
    frames[30:, :, :, 0] = frames[30:, :, :, 1]  # the red dot turns grey: tracker loses it
    rep = _report(frames)
    assert any("lost" in w for w in rep.warnings)


def test_check_clip_reads_the_folder_and_writes_check_png(tmp_path):
    pytest.importorskip("cv2")
    from real2sim.check import check_clip
    from real2sim.data import ClipMeta
    from real2sim.tracking import write_video

    folder = tmp_path / "slide_01"
    folder.mkdir()
    write_video(_clip(), folder / "video.mp4", FPS)
    ClipMeta(scene="sliding_block", fps=FPS, free=["friction"]).save(folder / "clip.json")
    rep = check_clip(folder)
    assert rep.ok, rep.warnings
    assert rep.release_frame == 19
    assert (folder / "check.png").exists()


def test_check_clip_on_a_downscaled_read_reports_full_size_pixels(tmp_path):
    pytest.importorskip("cv2")
    from real2sim.check import check_clip
    from real2sim.data import ClipMeta
    from real2sim.tracking import write_video

    folder = tmp_path / "slide_02"
    folder.mkdir()
    frames = _clip()
    write_video(frames, folder / "video.mp4", FPS)
    ClipMeta(scene="sliding_block", fps=FPS, free=["friction"], downscale=2).save(folder / "clip.json")
    rep = check_clip(folder)
    assert rep.ok, rep.warnings
    assert rep.release_frame == 19
    assert rep.size == (frames.shape[2], frames.shape[1])
