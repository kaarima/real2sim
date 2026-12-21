"""Check a recorded clip right after filming, before any fitting.

Runs the clip's tracker and release detection and looks for the usual capture
mistakes: too little rest before the release, the object lost or leaving the view,
the phone moving or the exposure changing during the clip, a frame rate in
``clip.json`` that doesn't match the file. It is cheap, so every take can be checked
on the spot and filmed again if needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .tracking import Track, detect_motion_start


def to_gray(img: np.ndarray) -> np.ndarray:
    return np.asarray(img, float) @ np.array([0.299, 0.587, 0.114])


def phase_shift(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Translation (du, dv) that moves gray image ``a`` onto ``b``, by phase correlation
    with a Hann window and a parabolic sub-pixel peak. A small moving object barely
    changes it: the peak comes from the whole static scene."""
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    fa = np.fft.fft2((a - a.mean()) * win)
    fb = np.fft.fft2((b - b.mean()) * win)
    cross = fb * np.conj(fa)
    r = np.real(np.fft.ifft2(cross / (np.abs(cross) + 1e-9)))
    i, j = np.unravel_index(np.argmax(r), r.shape)

    def sub(m, c, p):  # parabola through the peak and its two neighbours
        denom = m - 2 * c + p
        return 0.5 * (m - p) / denom if denom != 0 else 0.0

    di = i + sub(r[i - 1, j], r[i, j], r[(i + 1) % h, j])
    dj = j + sub(r[i, j - 1], r[i, j], r[i, (j + 1) % w])
    di = di - h if di > h / 2 else di
    dj = dj - w if dj > w / 2 else dj
    return np.array([dj, di])


@dataclass
class ClipReport:
    n_frames: int
    fps: float
    size: tuple[int, int]  # (width, height)
    tracker: str
    found: float  # fraction of frames from the release on where the object was found
    release_frame: int | None
    rest_s: float  # time at rest before the release
    motion_s: float  # time from the release to the end of the clip
    camera_shift_px: float  # how far the whole image moved between first and last frame
    brightness_change: float  # relative change of the scene's mean brightness, first to last frame
    object_px: float  # median size of the object (tracker's area: pixels, or PSR x100 for appearance)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings

    def summary(self) -> str:
        w, h = self.size
        lines = [
            f"{self.n_frames} frames at {self.fps:g} fps, {w}x{h}, tracker: {self.tracker}",
            f"object found in {100 * self.found:.0f} % of frames after the release",
            (
                f"release at frame {self.release_frame} ({self.rest_s:.2f} s at rest), {self.motion_s:.2f} s of motion"
                if self.release_frame is not None
                else "no release found"
            ),
            f"camera moved {self.camera_shift_px:.2f} px, brightness changed {100 * self.brightness_change:+.1f} %",
        ]
        lines += [f"WARNING: {m}" for m in self.warnings] or ["OK"]
        return "\n".join(lines)


def check_track(
    frames: np.ndarray,
    fps: float,
    track: Track,
    tracker: str = "marker",
    file_fps: float | None = None,
    start_frame: int | None = None,
    min_rest_s: float = 0.5,
    min_found: float = 0.9,
    max_shift_px: float = 0.5,
    max_brightness: float = 0.05,
    min_object_px: float = 30.0,
    border_px: float = 3.0,
    factor: int = 1,
) -> ClipReport:
    """Report on ``frames`` tracked as ``track`` (see the module docstring).

    ``frames`` may be shrunk by ``factor`` while ``track`` is in full-size pixels (as
    :func:`~real2sim.pipeline.track_frames` returns it); sizes and shifts are reported
    in full-size pixels."""
    n, h, w = frames.shape[:3]
    h, w = h * factor, w * factor
    warnings: list[str] = []
    if file_fps is not None and file_fps > 0 and abs(file_fps - fps) > 0.02 * fps:
        warnings.append(
            f"clip.json says {fps:g} fps but the file plays at {file_fps:g} fps; slow-motion files often "
            "play at 30: put the capture rate in clip.json"
        )
    release = start_frame
    if release is None:
        try:
            release = detect_motion_start(track.raw)
        except ValueError as e:
            warnings.append(f"release not found ({e})")
    after = track.found[release:] if release is not None else track.found
    found = float(after.mean()) if len(after) else 0.0
    rest_s = (release or 0) / fps
    motion_s = (n - 1 - (release or 0)) / fps
    if release is not None and rest_s < min_rest_s:
        warnings.append(f"only {rest_s:.2f} s at rest before the release; hold still for ~1 s first")
    if found < min_found:
        warnings.append(f"object lost in {100 * (1 - found):.0f} % of the frames after the release")
    pts = track.raw[track.found]
    if len(pts) and (
        (pts[:, 0] < border_px).any() or (pts[:, 0] > w - border_px).any()
        or (pts[:, 1] < border_px).any() or (pts[:, 1] > h - border_px).any()
    ):
        warnings.append("the object reaches the edge of the image; move the phone back or zoom out")
    first, last = to_gray(frames[0]), to_gray(frames[-1])
    shift = factor * float(np.linalg.norm(phase_shift(first, last)))
    if shift > max_shift_px:
        warnings.append(f"the phone moved ({shift:.1f} px between first and last frame); use a tripod")
    bright = float(last.mean() / max(first.mean(), 1e-6) - 1.0)
    if abs(bright) > max_brightness:
        warnings.append(f"brightness changed by {100 * bright:+.0f} %; lock exposure before recording")
    size = float(np.median(track.area[track.found])) if track.found.any() else 0.0
    if tracker != "appearance" and track.found.any() and size < min_object_px:
        warnings.append(f"the object is only ~{size:.0f} pixels; move closer or use a bigger marker")
    return ClipReport(
        n_frames=n, fps=fps, size=(w, h), tracker=tracker, found=found, release_frame=release,
        rest_s=rest_s, motion_s=motion_s, camera_shift_px=shift, brightness_change=bright,
        object_px=size, warnings=warnings,
    )


def check_clip(folder: str | Path, write_png: bool = True) -> ClipReport:
    """Check one recorded clip folder (``video.mp4`` + ``clip.json``); writes
    ``check.png`` next to them (first frame, the track drawn in, warnings listed)."""
    from .data import Clip
    from .pipeline import track_frames
    from .tracking import read_video

    clip = Clip.open(folder)
    meta = clip.meta
    factor = clip.read_factor()
    frames, file_fps = read_video(clip.video, max_frames=meta.end_frame, factor=factor)
    track = track_frames(frames, meta, factor)
    report = check_track(frames, meta.fps, track, meta.tracker_name, file_fps, meta.start_frame, factor=factor)
    if write_png:
        overlay(frames, track.scaled(1 / factor), report).save(Path(folder) / "check.png")
    return report


def overlay(frames: np.ndarray, track: Track, report: ClipReport | None = None):
    """First frame with the tracked path drawn on it (green: found, the release frame in
    red) and the report's warnings written at the top. Returns a PIL image."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(np.asarray(frames[0], np.uint8)).convert("RGB")
    d = ImageDraw.Draw(im)
    pts = [tuple(p) for p in track.raw if np.isfinite(p[0])]
    if len(pts) > 1:
        d.line(pts, fill=(40, 220, 40), width=1)
    for p in pts[:: max(1, len(pts) // 60)]:
        d.ellipse([p[0] - 1.5, p[1] - 1.5, p[0] + 1.5, p[1] + 1.5], outline=(40, 220, 40))
    if report is not None and report.release_frame is not None and np.isfinite(track.raw[report.release_frame, 0]):
        u, v = track.raw[report.release_frame]
        d.ellipse([u - 4, v - 4, u + 4, v + 4], outline=(230, 30, 30), width=2)
    if report is not None:
        text = report.warnings or ["OK"]
        for k, line in enumerate(text):
            d.rectangle([0, 14 * k, 6 * len(line) + 8, 14 * k + 13], fill=(255, 255, 255))
            d.text((4, 14 * k + 1), line, fill=(200, 0, 0) if report.warnings else (0, 120, 0))
    return im
