import numpy as np
import pytest

from real2sim.appearance import MosseFilter, gaussian_peak, psr, sample_patch, to_gray, track_object
from test_render import needs_gl

H, W = 240, 320


def _textured_clip(path, hide=()):
    """A 30x30 random-texture object moving over a blocky background, gray only, so no
    colour cue. Frames in ``hide`` cover it with a background-coloured card."""
    rng = np.random.default_rng(0)
    bg = np.kron(rng.uniform(60, 140, (H // 8, W // 8)), np.ones((8, 8)))
    tex = np.kron(rng.uniform(0, 255, (6, 6)), np.ones((5, 5)))
    yy, xx = np.mgrid[0:H, 0:W] + 0.5
    frames = []
    for i, (u, v) in enumerate(path):
        img = bg.copy()
        lx, ly = xx - (u - 15), yy - (v - 15)
        m = (lx >= 0) & (lx < 30) & (ly >= 0) & (ly < 30)
        img[m] = tex[ly[m].astype(int), lx[m].astype(int)]
        if i in hide:
            img[m] = 100.0
        frames.append(np.repeat(img[..., None], 3, -1).astype(np.uint8))
    return np.array(frames)


def _path(n=40):
    t = np.arange(n)
    return np.stack([60 + 5.5 * t - 0.05 * t**2, 120 + 0.3 * t], 1) + 0.37


def test_sample_patch_is_exact_on_a_linear_image():
    """Bilinear sampling of a plane returns the plane, rotated and zoomed included."""
    yy, xx = np.mgrid[0:60, 0:80].astype(float)
    img = 2.0 * xx + 3.0 * yy  # value at array coords (x, y); pixel centre +0.5
    p = sample_patch(img, (40.5, 30.5), 9)
    assert p[4, 4] == pytest.approx(2 * 40 + 3 * 30)
    assert p[4, 5] - p[4, 4] == pytest.approx(2.0)
    rot = sample_patch(img, (40.5, 30.5), 9, angle=np.pi / 2)
    assert rot[4, 5] - rot[4, 4] == pytest.approx(3.0)  # x step now walks along y
    zoom = sample_patch(img, (40.5, 30.5), 9, scale=2.0)
    assert zoom[4, 5] - zoom[4, 4] == pytest.approx(1.0)


def test_filter_finds_a_shifted_patch_to_subpixel():
    rng = np.random.default_rng(1)
    img = np.kron(rng.uniform(0, 255, (20, 20)), np.ones((4, 4)))
    model = MosseFilter.train(img, (40.0, 40.0), size=32)
    uv, quality, _ = model.locate(img, (43.3, 38.6))  # search centred 3.3 px off
    assert uv == pytest.approx([40.0, 40.0], abs=0.3)
    assert quality > 20


def test_psr_is_high_for_a_peak_and_low_for_noise():
    peak = gaussian_peak(32, 2.0) + 0.01 * np.random.default_rng(0).normal(size=(32, 32))
    noise = np.random.default_rng(1).normal(size=(32, 32))
    assert psr(peak, (15, 15)) > 30
    i, j = np.unravel_index(np.argmax(noise), noise.shape)
    assert psr(noise, (i, j)) < 6


def test_tracks_an_unmarked_object_to_half_a_pixel():
    path = _path()
    tr = track_object(_textured_clip(path), 30.0, tuple(path[0]))
    assert tr.found.all()
    assert np.abs(tr.raw - path).max() < 1.0  # texture drawn on whole pixels: +-0.5 px
    assert np.abs(tr.raw - path).mean() < 0.5
    assert to_gray(np.zeros((2, 2, 3), np.uint8)).shape == (2, 2)


def test_occluded_frames_are_reported_lost_and_the_object_is_found_again():
    path = _path()
    hide = range(15, 19)
    tr = track_object(_textured_clip(path, hide), 30.0, tuple(path[0]))
    assert not tr.found[list(hide)].any()
    after = np.arange(19, len(path))
    assert tr.found[after].all()
    assert np.abs(tr.raw[after] - path[after]).max() < 1.0


@needs_gl
def test_tracks_the_rendered_block_without_its_colour():
    """The sliding block in gray: the filter learns the block's look in frame 0 and
    follows the tracked point within half a pixel of its projection."""
    from real2sim.render import synthetic_video
    from real2sim.scenes import get_scene

    frames, _, px = synthetic_video(get_scene("sliding_block"), {"friction": 0.5, "initial_velocity": 2.4}, duration=1.0, fps=30)
    gray = np.repeat((frames.astype(float) @ [0.299, 0.587, 0.114])[..., None], 3, -1).astype(np.uint8)
    tr = track_object(gray, 30, tuple(px[0]))
    assert tr.found.all()
    assert np.abs(tr.raw - px).max() < 1.0
