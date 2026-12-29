"""Check a recorded clip right after filming, before any fitting.

Runs the clip's tracker and release detection and looks for the usual capture
mistakes: too little rest before the release, the object lost or leaving the view,
the phone moving or the exposure changing during the clip, a frame rate in
``clip.json`` that doesn't match the file, frames dropped, repeated or unevenly
spaced. It is cheap, so every take can be checked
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


def timing_problems(
    times: np.ndarray, max_gap: float = 1.5, max_jitter: float = 0.1, first_frame: int = 0
) -> list[str]:
    """Warnings about the frame time stamps ``times`` (seconds, one per frame): frames
    the phone dropped (a gap over ``max_gap`` times the usual spacing) and a variable
    frame rate (spacing that varies by more than ``max_jitter``, gaps left out). The fit
    then places each frame at its stamp (:func:`~real2sim.pipeline.clip_times`), but a
    dropped frame still hides the motion it would have shown.
    ``first_frame`` is the index of ``times[0]`` in the clip, for the frame numbers in
    the messages."""
    dt = np.diff(np.asarray(times, float))
    if len(dt) < 2:
        return []
    usual = float(np.median(dt))
    if usual <= 0:
        return ["the file's frame time stamps don't increase; re-export the video"]
    warnings = []
    gaps = np.flatnonzero(dt > max_gap * usual)
    if len(gaps):
        missing = int(sum(round(dt[i] / usual) - 1 for i in gaps))
        i = int(gaps[0])
        warnings.append(
            f"~{missing} frame(s) missing in {len(gaps)} gap(s), the first after frame {first_frame + i} "
            f"({dt[i]:.3f} s where {usual:.3f} s is usual); the phone dropped frames: film again "
            "with more light or at a lower resolution"
        )
    even = np.delete(dt, gaps)
    spread = float(np.std(even) / usual) if len(even) > 1 else 0.0
    if spread > max_jitter:
        warnings.append(
            f"frame spacing varies by {100 * spread:.0f} % (variable frame rate); set a fixed "
            "frame rate in the camera app if it has one"
        )
    return warnings


def repeated_frames(
    frames: np.ndarray, raw: np.ndarray, start: int = 0, tol: float = 10.0, min_step_px: float = 1.0
) -> list[int]:
    """Frames (from ``start`` on) that are a copy of the frame before while the object
    is moving: no pixel changed by more than ``tol`` grey levels, yet the tracked point
    ``raw`` moved by over ``min_step_px`` from the frame before to the frame after. A
    phone does this in low light, filling a frame it missed with the last one, and the
    object then seems to stop for a frame. ``tol`` leaves room for the file's compression:
    a copy decodes a few grey levels off the frame it copies (5 for an mp4v file), while
    a frame where the object moved differs by far more around it."""
    out = []
    for i in range(max(start, 1), len(frames) - 1):
        step = raw[i + 1] - raw[i - 1]
        if not np.all(np.isfinite(step)) or np.linalg.norm(step) <= min_step_px:
            continue
        diff = np.abs(frames[i].astype(np.int16) - frames[i - 1].astype(np.int16))
        if diff.max() <= tol:
            out.append(i)
    return out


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
    times: np.ndarray | None = None,
) -> ClipReport:
    """Report on ``frames`` tracked as ``track`` (see the module docstring).

    ``frames`` may be shrunk by ``factor`` while ``track`` is in full-size pixels (as
    :func:`~real2sim.pipeline.track_frames` returns it); sizes and shifts are reported
    in full-size pixels. ``times`` are the frames' time stamps in the file (see
    :func:`~real2sim.tracking.frame_times`); from the release on they are checked for
    dropped frames and an uneven frame rate."""
    n, h, w = frames.shape[:3]
    h, w = h * factor, w * factor
    warnings: list[str] = []
    if times is not None and len(times) > 2:
        # the header's rate is an average: dropped frames pull it down. The usual spacing
        # between stamps is the rate the phone actually recorded at.
        file_fps = 1.0 / max(float(np.median(np.diff(times))), 1e-9)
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
    if times is not None:
        warnings += timing_problems(times[release or 0 :], first_frame=release or 0)
    copies = repeated_frames(frames, track.raw, (release or 0) + 1)  # the release frame still rests
    if copies:
        warnings.append(
            f"{len(copies)} frame(s) repeat the one before while the object moves (first: frame "
            f"{copies[0]}); the phone filled in frames it missed: film again with more light"
        )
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
    from .tracking import frame_times, read_video

    clip = Clip.open(folder)
    meta = clip.meta
    factor = clip.read_factor()
    frames, file_fps = read_video(clip.video, max_frames=meta.end_frame, factor=factor)
    track = track_frames(frames, meta, factor)
    times = frame_times(clip.video, max_frames=len(frames))
    report = check_track(
        frames, meta.fps, track, meta.tracker_name, file_fps, meta.start_frame, factor=factor, times=times
    )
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
