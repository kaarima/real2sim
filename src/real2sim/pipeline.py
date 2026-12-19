"""End-to-end calibration: video frames -> marker track -> identified scene parameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .calib import SceneView
from .data import Clip
from .heldout import Forecast, forecast
from .identify import TIME_OFFSET, Identification, Posterior, Problem, identify, identify_curriculum, laplace
from .joint import JointIdentification, JointProblem, identify_joint
from .scenes import CameraSpec, Scene, get_scene
from .tracking import ColorSpec, Track, detect_motion_start, track_marker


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
    max_offset_frames: float = 1.0,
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
        scene,
        observed,
        free=list(free),
        fixed=dict(fixed or {}),
        fps=fps,
        loss=loss,
        camera=camera,
        image_size=tuple(image_size),
        max_offset_frames=max_offset_frames,
    )
    if curriculum:
        result = identify_curriculum(problem, curriculum, max_evals=max_evals, restarts=restarts, seed=seed)
    else:
        result = identify(problem, max_evals=max_evals, restarts=restarts, seed=seed)
    posterior = laplace(problem, result.u)
    return Calibration(track=track, problem=problem, result=result, posterior=posterior)


# Scenes whose loss is rugged (contacts): fit growing prefixes of the track first.
CURRICULUM = {"bouncing_ball": (0.4, 0.7, 1.0)}


@dataclass
class ClipRun:
    clip: Clip
    start_frame: int  # first fitted frame (given, or the last frame at rest)
    auto_start: bool  # True when start_frame was found by detect_motion_start
    calibration: Calibration

    @property
    def params(self) -> dict[str, float]:
        return self.calibration.params

    @property
    def time_offset(self) -> float:
        """Sim time of the first fitted frame (0 unless the start was found automatically)."""
        return self.calibration.result.estimate.get(TIME_OFFSET, 0.0)


@dataclass
class _Prepared:
    clip: Clip
    view: SceneView
    track: Track  # from the first fitted frame on
    start: int  # first fitted frame, in frames of clip.frames()
    image_size: tuple[int, int]


def _prepare(folder: str | Path, view: SceneView | None) -> _Prepared:
    """Open a clip folder, load its view, track the marker and find the release."""
    clip = Clip.open(folder)
    if view is None:
        path = clip.view_path()
        if path is None:
            raise FileNotFoundError(f"no view.json in {clip.path} or {clip.path.parent}: calibrate the camera first")
        view = SceneView.load(path)
    frames, fps = clip.frames()
    track = track_marker(frames, fps, color=clip.meta.color)
    start = detect_motion_start(track.raw) if clip.meta.start_frame is None else 0
    return _Prepared(clip, view, track.slice(start), start, (frames.shape[2], frames.shape[1]))


def run_clip(folder: str | Path, view: SceneView | None = None, **fit) -> ClipRun:
    """Calibrate the scene of one recorded clip folder (``clip.json`` + ``video.mp4``).

    ``view`` defaults to ``view.json`` in the clip folder or its session folder (see
    :meth:`SceneView.save`). With ``"start_frame": null`` in ``clip.json`` the release is
    found by :func:`detect_motion_start` and the sub-frame start is fitted as
    ``time_offset``. ``fit`` goes to :func:`calibrate_from_track` (e.g. ``max_evals``).
    """
    prep = _prepare(folder, view)
    meta = prep.clip.meta
    free = list(meta.free)
    auto = meta.start_frame is None
    if auto:
        free.append(TIME_OFFSET)
        fit.setdefault("max_offset_frames", 2.0)
    fit.setdefault("curriculum", CURRICULUM.get(meta.scene))
    cal = calibrate_from_track(
        prep.track, meta.fps, get_scene(meta.scene), prep.view, free, fixed=meta.known, image_size=prep.image_size, **fit
    )
    return ClipRun(clip=prep.clip, start_frame=(meta.start_frame or 0) + prep.start, auto_start=auto, calibration=cal)


def forecast_clip(folder: str | Path, physics: Mapping[str, float], view: SceneView | None = None, **kwargs) -> Forecast:
    """Held-out check on a clip folder: predict it with frozen ``physics`` (e.g. the
    ``params`` of a :class:`ClipRun` on another take), estimating only its initial
    conditions, and the start time when ``start_frame`` is null, from its first
    quarter. ``kwargs`` go to :func:`real2sim.heldout.forecast`."""
    prep = _prepare(folder, view)
    meta = prep.clip.meta
    scene = get_scene(meta.scene)
    observed = prep.view.to_sim_pixels(prep.track.raw)
    kwargs.setdefault("time_offset", meta.start_frame is None)
    physics = {**scene.physics(physics), **scene.physics(meta.known)}
    return forecast(scene, physics, observed, meta.fps, camera=prep.view.camera, image_size=prep.image_size, **kwargs)


@dataclass
class TakesRun:
    """Several takes of one object fitted together (see :func:`run_takes`)."""

    clips: list[Clip]
    start_frames: list[int]
    problem: JointProblem
    result: JointIdentification

    @property
    def physics(self) -> dict[str, float]:
        """Shared physics, ready for :func:`forecast_clip` on another take."""
        return self.result.physics

    @property
    def launches(self) -> list[dict[str, float]]:
        """Per take: its initial conditions (and ``time_offset`` when fitted)."""
        return [{k: p[k] for k in loc} for p, loc in zip(self.result.clips, self.problem.local)]

    @property
    def rmse_px(self) -> list[float]:
        return [float(np.sqrt(f / 2)) for f in self.result.clip_losses]


def run_takes(folders: Sequence[str | Path], view: SceneView | None = None, **fit) -> TakesRun:
    """Fit several takes of the same object together: shared physics, one launch per take.

    Every ``clip.json`` must name the same scene and the same free physics parameters
    (free initial conditions may differ). Physics values in ``known`` must agree
    between takes; initial conditions in ``known`` (e.g. a measured drop height) are
    used per take. Takes with ``"start_frame": null`` get their own ``time_offset``.
    ``fit`` goes to :func:`real2sim.joint.identify_joint`.
    """
    if len(folders) < 2:
        raise ValueError("run_takes needs at least two takes; use run_clip for one")
    preps = [_prepare(f, view) for f in folders]
    metas = [p.clip.meta for p in preps]
    scene_name = metas[0].scene
    if any(m.scene != scene_name for m in metas):
        raise ValueError(f"takes show different scenes: {sorted({m.scene for m in metas})}")
    scene = get_scene(scene_name)
    initial = set(scene.initial_conditions)
    shared = [n for n in metas[0].free if n not in initial]
    known_physics = scene.physics(metas[0].known)
    for m in metas[1:]:
        if [n for n in m.free if n not in initial] != shared:
            raise ValueError(f"every take must free the same physics: {shared} vs {m.free}")
        if scene.physics(m.known) != known_physics:
            raise ValueError("known physics values differ between takes")
    clips = []
    for prep in preps:
        meta = prep.clip.meta
        local = [n for n in meta.free if n in initial]
        if meta.start_frame is None:
            local.append(TIME_OFFSET)
        clips.append(
            Problem(
                scene,
                prep.view.to_sim_pixels(prep.track.raw),
                free=shared + local,
                fixed=dict(meta.known),
                fps=meta.fps,
                camera=prep.view.camera,
                image_size=prep.view.image_size,
                max_offset_frames=2.0,
            )
        )
    problem = JointProblem(clips, shared)
    fit.setdefault("curriculum", CURRICULUM.get(scene_name))
    result = identify_joint(problem, **fit)
    starts = [(m.start_frame or 0) + p.start for m, p in zip(metas, preps)]
    return TakesRun(clips=[p.clip for p in preps], start_frames=starts, problem=problem, result=result)
