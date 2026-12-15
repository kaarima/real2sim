"""End-to-end calibration: video frames -> marker track -> identified scene parameters."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .calib import SceneView
from .data import Clip, find_clips
from .identify import TIME_OFFSET, Identification, Posterior, Problem, identify, identify_curriculum, laplace
from .scenes import CameraSpec, Scene, get_scene
from .tracking import ColorSpec, Track, detect_motion_start, read_video, track_marker


@dataclass
class Calibration:
    track: Track
    problem: Problem
    result: Identification
    posterior: Posterior

    @property
    def params(self) -> dict[str, float]:
        return self.result.params

    @property
    def rmse_px(self) -> float:
        return float(np.sqrt(self.result.loss / 2))


def calibrate_from_frames(
    frames: np.ndarray,
    fps: float,
    scene: Scene,
    camera: CameraSpec | SceneView,
    free: Sequence[str],
    fixed: Mapping[str, float] | None = None,
    color: ColorSpec | None = None,
    **fit,
) -> Calibration:
    """Track the scene's marker in ``frames`` and fit ``free`` parameters to the pixel track.

    Assumes frame 0 is the start of the simulated motion. ``camera`` is either the ideal
    camera the video was rendered with (synthetic clips) or a :class:`SceneView` from a
    checkerboard or ruler (real clips): its pixels are then mapped into the ideal camera
    first. ``fit`` goes to :func:`calibrate_from_track`.
    """
    h, w = frames.shape[1:3]
    track = track_marker(frames, fps, color=color)
    return calibrate_from_track(track, fps, scene, camera, free, fixed, image_size=(w, h), **fit)


def calibrate_from_track(
    track: Track,
    fps: float,
    scene: Scene,
    camera: CameraSpec | SceneView,
    free: Sequence[str],
    fixed: Mapping[str, float] | None = None,
    image_size: tuple[int, int] | None = None,
    loss: str = "position",
    max_evals: int = 1500,
    restarts: int = 1,
    seed: int = 0,
    curriculum: Sequence[float] | None = None,
) -> Calibration:
    """Fit ``free`` parameters to an existing pixel track (see :func:`calibrate_from_frames`).

    ``curriculum`` (e.g. ``(0.4, 0.7, 1.0)``) fits growing prefixes of the track first,
    which helps for bounces and other contact-rich motions.
    """
    observed = track.raw
    if isinstance(camera, SceneView):
        if image_size is not None and tuple(image_size) != camera.image_size:
            raise ValueError(f"video is {image_size} but the camera was calibrated at {camera.image_size}")
        observed = camera.to_sim_pixels(track.raw)
        image_size, camera = camera.image_size, camera.camera
    if image_size is None:
        raise ValueError("image_size is needed with an ideal CameraSpec")
    problem = Problem(
        scene, observed, free=list(free), fixed=dict(fixed or {}), fps=fps, loss=loss, camera=camera, image_size=tuple(image_size)
    )
    if curriculum:
        result = identify_curriculum(problem, curriculum, max_evals=max_evals, restarts=restarts, seed=seed)
    else:
        result = identify(problem, max_evals=max_evals, restarts=restarts, seed=seed)
    posterior = laplace(problem, result.u)
    return Calibration(track=track, problem=problem, result=result, posterior=posterior)


# -- recorded clips (docs/capture_guide.md) ---------------------------------------------


@dataclass
class ClipFit:
    clip: Clip
    calibration: Calibration
    release_frame: int  # last video frame before the motion starts (detected or from clip.json)
    detected: bool  # release_frame came from detect_motion_start

    @property
    def time_offset(self) -> float | None:
        """Fitted sim time of ``release_frame`` (s), between -1 frame and 0 when detected."""
        return self.calibration.result.estimate.get(TIME_OFFSET)

    def to_dict(self) -> dict:
        cal = self.calibration
        post = cal.posterior
        return {
            "scene": self.clip.meta.scene,
            "params": cal.params,
            "estimate": cal.result.estimate,
            "std_natural": post.std,
            "interval_2sigma": {n: list(post.interval(n)) for n in post.mean},
            "unidentified": post.unidentified,
            "rmse_px": cal.rmse_px,
            "frames_used": int(len(cal.track.raw)),
            "frames_tracked": int(cal.track.found.sum()),
            "release_frame": self.release_frame,
            "release_detected": self.detected,
            "evals": cal.result.evals,
        }


def run_clip(
    clip: Clip | str | Path,
    camera: CameraSpec | SceneView,
    *,
    rest_frames: int = 10,
    fit_time_offset: bool = True,
    **fit,
) -> ClipFit:
    """Calibrate one recorded clip folder (``video.mp4`` + ``clip.json``).

    Tracks the marker through the whole video, finds the release (the clip starts
    with ~1 s at rest, see the capture guide) unless ``clip.json`` gives
    ``start_frame``, and fits the clip's ``free`` parameters plus ``time_offset``
    (where between two frames the release happened) to the motion from there on.
    ``camera`` is the session's :class:`SceneView` (or an ideal camera for synthetic
    clips). ``fit`` goes to :func:`calibrate_from_track`.
    """
    clip = clip if isinstance(clip, Clip) else Clip.open(clip)
    meta = clip.meta
    frames, _ = read_video(clip.video, max_frames=meta.end_frame)
    h, w = frames.shape[1:3]
    track = track_marker(frames, meta.fps, color=meta.color)
    detected = meta.start_frame is None
    start = detect_motion_start(track.raw, rest_frames=rest_frames) if detected else meta.start_frame
    free = list(meta.free)
    if fit_time_offset and TIME_OFFSET not in free:
        free.append(TIME_OFFSET)
    cal = calibrate_from_track(
        track.slice(start), meta.fps, get_scene(meta.scene), camera, free, meta.known, image_size=(w, h), **fit
    )
    return ClipFit(clip=clip, calibration=cal, release_frame=int(start), detected=detected)


def run_session(folder: str | Path, camera: CameraSpec | SceneView | None = None, **fit) -> list[ClipFit]:
    """Calibrate every clip below ``folder`` and write ``fit.json`` next to each ``clip.json``.

    The camera defaults to the session's ``view.json`` (a saved :class:`SceneView`).
    """
    folder = Path(folder)
    if camera is None:
        camera = SceneView.load(folder / "view.json")
    results = []
    for clip in find_clips(folder):
        res = run_clip(clip, camera, **fit)
        (clip.path / "fit.json").write_text(json.dumps(res.to_dict(), indent=2) + "\n")
        results.append(res)
    return results
