"""End-to-end calibration: video frames -> marker track -> identified scene parameters."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .appearance import track_object
from .background import track_moving
from .calib import SceneView
from .check import repeated_frames, timing_problems
from .data import Clip, ClipMeta, find_clips
from .identify import (
    TIME_OFFSET,
    Identification,
    JointProblem,
    Posterior,
    Problem,
    clip_name,
    identify,
    identify_curriculum,
    laplace,
)
from .scenes import CameraSpec, Scene, get_scene
from .tracking import ColorSpec, Track, detect_motion_start, frame_times, read_video, track_marker
from .validate import HeldOut, predict_heldout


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
    target: str | None = None,
    times: np.ndarray | None = None,
) -> Calibration:
    """Fit ``free`` parameters to an existing pixel track (see :func:`calibrate_from_frames`).

    ``curriculum`` (e.g. ``(0.4, 0.7, 1.0)``) fits growing prefixes of the track first,
    which helps for bounces and other contact-rich motions. ``target`` names the scene's
    site that the track follows (e.g. a rolling can's ``"center"``). ``times`` are the
    frames' times when they are unevenly spaced (:func:`clip_times`).
    """
    problem = make_problem(track, fps, scene, camera, free, fixed, image_size, loss, target, times)
    if curriculum:
        result = identify_curriculum(problem, curriculum, max_evals=max_evals, restarts=restarts, seed=seed)
    else:
        result = identify(problem, max_evals=max_evals, restarts=restarts, seed=seed)
    posterior = laplace(problem, result.u)
    return Calibration(track=track, problem=problem, result=result, posterior=posterior)


def make_problem(
    track: Track,
    fps: float,
    scene: Scene,
    camera: CameraSpec | SceneView,
    free: Sequence[str],
    fixed: Mapping[str, float] | None = None,
    image_size: tuple[int, int] | None = None,
    loss: str = "position",
    target: str | None = None,
    times: np.ndarray | None = None,
) -> Problem:
    """The fitting problem for a pixel track, in the simulator's ideal camera. ``times``:
    each frame's time when the frames are unevenly spaced, else ``None`` (i / fps)."""
    observed = track.raw
    if isinstance(camera, SceneView):
        if image_size is not None and tuple(image_size) != camera.image_size:
            raise ValueError(f"video is {image_size} but the camera was calibrated at {camera.image_size}")
        observed = camera.to_sim_pixels(track.raw)
        image_size, camera = camera.image_size, camera.camera
    if image_size is None:
        raise ValueError("image_size is needed with an ideal CameraSpec")
    return Problem(
        scene,
        observed,
        free=list(free),
        fixed=dict(fixed or {}),
        fps=fps,
        loss=loss,
        camera=camera,
        image_size=tuple(image_size),
        target=target,
        times=times,
    )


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
            "uneven_frames": cal.problem.times is not None,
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
    track, start, detected, (w, h) = _track_clip(clip, rest_frames)
    free = list(meta.free)
    if fit_time_offset and TIME_OFFSET not in free:
        free.append(TIME_OFFSET)
    times = _release_times(clip, start, len(track.raw))
    cal = calibrate_from_track(
        track, meta.fps, clip.scene(), camera, free, meta.known, image_size=(w, h), target=meta.target,
        times=times, **fit,
    )
    return ClipFit(clip=clip, calibration=cal, release_frame=int(start), detected=detected)


def track_frames(frames: np.ndarray, meta: ClipMeta, factor: int = 1) -> Track:
    """Track a clip's object with the tracker its ``clip.json`` asks for.

    ``frames`` may be shrunk by ``factor`` (:func:`~real2sim.tracking.read_video`);
    ``point`` and ``patch`` in clip.json are full-size pixels, and so is the track
    returned."""
    point = None if meta.point is None else (meta.point[0] / factor, meta.point[1] / factor)
    if meta.tracker_name == "marker":
        track = track_marker(frames, meta.fps, color=meta.color, min_area=max(1, round(3 / factor**2)))
    elif meta.tracker_name == "appearance":  # no marker: follow the clicked point by its look
        track = track_object(frames, meta.fps, point, size=2 * max(4, round(meta.patch / factor / 2)))
    else:  # no marker, small or plain object, phone on a tripod: subtract the empty scene
        track = track_moving(frames, meta.fps, point, keep_offset=point is not None)
    return track.scaled(factor) if factor != 1 else track


def clip_times(stamps: np.ndarray, fps: float) -> np.ndarray | None:
    """Frame times (s, the first at 0) for a fit, from the file's time stamps of the frames
    it uses, or ``None`` when the frames are evenly spaced and ``i / fps`` will do.

    The stamps are scaled so that their usual spacing is ``1 / fps`` (``clip.json``'s
    rate): a slow-motion file plays at 30 fps but was filmed at 240, and the stamps only
    tell where the phone dropped a frame or changed its rate. Stamps that don't increase
    give ``None`` too (``check_clip`` reports them)."""
    stamps = np.asarray(stamps, float)
    dt = np.diff(stamps)
    if len(dt) < 2 or np.any(dt <= 0) or not timing_problems(stamps):
        return None
    return (stamps - stamps[0]) / (float(np.median(dt)) * fps)


def _release_times(clip: Clip, start: int, n: int) -> np.ndarray | None:
    """:func:`clip_times` for the ``n`` frames from ``start`` on, ``None`` if the file
    gives no time stamp for each of them."""
    stamps = frame_times(clip.video, max_frames=start + n)[start:]
    return clip_times(stamps, clip.meta.fps) if len(stamps) == n else None


def _track_clip(clip: Clip, rest_frames: int = 10) -> tuple[Track, int, bool, tuple[int, int]]:
    """Track a clip's object with the tracker ``clip.json`` asks for (the marker by
    default, its look when ``point`` is given, or the background subtraction) and find
    its release: (track from the release on, release
    frame, whether it was detected, (width, height)). Frames the phone repeated during
    the motion (:func:`~real2sim.check.repeated_frames`) are NaN in the track."""
    meta = clip.meta
    factor = clip.read_factor()
    frames, _ = read_video(clip.video, max_frames=meta.end_frame, factor=factor)
    w, h = clip.size()
    track = track_frames(frames, meta, factor)
    detected = meta.start_frame is None
    start = detect_motion_start(track.raw, rest_frames=rest_frames) if detected else meta.start_frame
    # a frame the phone filled with a copy of the one before shows the object where it was
    # a frame earlier: leave it out of the fit, as if the object was lost there
    copies = repeated_frames(frames, track.raw, start + 1)
    del frames
    if copies:
        track = Track(raw=track.raw.copy(), filtered=track.filtered, area=track.area)
        track.raw[copies] = np.nan
    return track.slice(start), int(start), detected, (w, h)


@dataclass
class ObjectFit:
    """Several clips of one object fitted together (:class:`~real2sim.identify.JointProblem`):
    one set of physics, each clip with its own start."""

    name: str
    clips: list[Clip]
    tracks: list[Track]
    release_frames: list[int]
    detected: list[bool]
    problem: JointProblem
    result: Identification
    posterior: Posterior

    @property
    def physics(self) -> dict[str, float]:
        return {n: self.result.estimate[n] for n in self.problem.shared}

    def clip_params(self, i: int) -> dict[str, float]:
        """Scene parameters of clip ``i`` (shared physics + its start + known values)."""
        p = self.problem.clip_params(self.result.estimate, i)
        p.pop(TIME_OFFSET, None)
        return p

    def rmse_px(self, i: int) -> float:
        sub = self.problem.problems[i]
        p = self.problem.clip_params(self.result.estimate, i)
        d = sub.predict(p) - sub.observed
        d = d[np.all(np.isfinite(d), axis=1)]
        return float(np.sqrt(np.mean(np.sum(d**2, axis=1))))

    def clip_dict(self, i: int) -> dict:
        """What goes in clip ``i``'s ``fit.json``: like :meth:`ClipFit.to_dict`, with the
        physics (and its uncertainty) from all the object's clips."""
        post = self.posterior
        own = self.problem.own[i]
        names = list(self.problem.shared) + [clip_name(n, i) for n in own]
        return {
            "scene": self.clips[i].meta.scene,
            "object": self.name,
            "joint_with": [c.path.name for c in self.clips],
            "params": self.clip_params(i),
            "estimate": {n: self.problem.clip_params(self.result.estimate, i)[n] for n in self.problem.problems[i].free},
            "std_natural": {n.split("[")[0]: post.std[n] for n in names},
            "interval_2sigma": {n.split("[")[0]: list(post.interval(n)) for n in names},
            "unidentified": post.unidentified,
            "rmse_px": self.rmse_px(i),
            "frames_used": int(len(self.tracks[i].raw)),
            "frames_tracked": int(self.tracks[i].found.sum()),
            "release_frame": self.release_frames[i],
            "release_detected": self.detected[i],
            "evals": self.result.evals,
        }


def run_object(
    clips: Sequence[Clip | str | Path],
    camera: CameraSpec | SceneView,
    *,
    shared: Sequence[str] | None = None,
    rest_frames: int = 10,
    fit_time_offset: bool = True,
    loss: str = "position",
    evals_per_param: int = 600,
    max_evals: int | None = None,
    restarts: int = 1,
    seed: int = 0,
) -> ObjectFit:
    """Fit several clips of one object at once: the physics is shared, each clip keeps its
    own start (launch speed, drop height, release angle) and ``time_offset``.

    ``shared`` defaults to the scene's physics parameters that every clip has free.
    The CMA-ES budget is ``evals_per_param`` per free parameter (unless ``max_evals``
    is given): a joint fit has many more parameters than a single clip. At 300 a
    9-parameter fit could stop with its loss 11 % above the converged one; 600 converged
    on every seed for 5, 7 and 9 parameters (``docs/results/joint_budget.md``).
    """
    clips = [c if isinstance(c, Clip) else Clip.open(c) for c in clips]
    scenes = {c.meta.scene for c in clips}
    if len(scenes) != 1:
        raise ValueError(f"clips of one object must share a scene, got {sorted(scenes)}")
    scene = get_scene(scenes.pop())
    problems, tracks, starts, detected = [], [], [], []
    for clip in clips:
        clip_scene = clip.scene()  # an arm take follows its own command
        track, start, det, size = _track_clip(clip, rest_frames)
        free = list(clip.meta.free)
        if fit_time_offset and TIME_OFFSET not in free:
            free.append(TIME_OFFSET)
        times = _release_times(clip, start, len(track.raw))
        meta = clip.meta
        problems.append(make_problem(track, meta.fps, clip_scene, camera, free, meta.known, size, loss, meta.target, times))
        tracks.append(track)
        starts.append(start)
        detected.append(det)
    if shared is None:
        shared = [n for n in scene.physics() if all(n in p.free for p in problems)]
    if not shared:
        raise ValueError("the clips have no physics parameter free in common")
    joint = JointProblem(problems, shared)
    result = identify(joint, max_evals=max_evals or evals_per_param * len(joint.specs), restarts=restarts, seed=seed)
    posterior = laplace(joint, result.u)
    name = clips[0].meta.object or clips[0].path.name
    return ObjectFit(name, clips, tracks, starts, detected, joint, result, posterior)


def run_session(
    folder: str | Path, camera: CameraSpec | SceneView | None = None, *, joint: bool = False, **fit
) -> list[ClipFit | ObjectFit]:
    """Calibrate every clip below ``folder`` and write ``fit.json`` next to each ``clip.json``.

    The camera defaults to the session's ``view.json`` (a saved :class:`SceneView`).
    With ``joint=True``, clips whose ``clip.json`` names the same ``object`` (two or
    more) are fitted together by :func:`run_object`; ``fit`` then goes to it. Other
    clips are fitted alone by :func:`run_clip`.
    """
    folder = Path(folder)
    if camera is None:
        camera = SceneView.load(folder / "view.json")
    clips = find_clips(folder)
    groups: dict[str, list[Clip]] = {}
    if joint:
        for c in clips:
            if c.meta.object:
                groups.setdefault(c.meta.object, []).append(c)
        groups = {k: v for k, v in groups.items() if len(v) > 1}
    grouped = {id(c) for g in groups.values() for c in g}
    results: list[ClipFit | ObjectFit] = []
    for clip in clips:
        if id(clip) in grouped:
            continue
        res = run_clip(clip, camera, **fit)
        (clip.path / "fit.json").write_text(json.dumps(res.to_dict(), indent=2) + "\n")
        results.append(res)
    for group in groups.values():
        obj = run_object(group, camera, **fit)
        for i, clip in enumerate(obj.clips):
            (clip.path / "fit.json").write_text(json.dumps(obj.clip_dict(i), indent=2) + "\n")
        results.append(obj)
    return results


@dataclass
class HeldOutClip:
    """A recorded clip predicted by physics calibrated on the object's other clips."""

    clip: Clip
    calibrated_on: list[Clip]
    release_frame: int
    calibrated: HeldOut  # with the physics fitted on ``calibrated_on``
    default: HeldOut  # with the scene's default physics (an uncalibrated simulator)

    def to_dict(self) -> dict:
        cal, dft = self.calibrated, self.default
        return {
            "scene": self.clip.meta.scene,
            "object": self.clip.meta.object,
            "calibrated_on": [c.path.name for c in self.calibrated_on],
            "physics": cal.physics,
            "start": cal.start,
            "warmup_frames": cal.warmup_frames,
            "frames_used": int(len(cal.observed)),
            "release_frame": self.release_frame,
            "rmse_warmup_px": cal.rmse_warmup,
            "rmse_future_px": cal.rmse_future,
            "final_error_px": cal.final_error,
            "default_physics": dft.physics,
            "default_rmse_future_px": dft.rmse_future,
            "default_final_error_px": dft.final_error,
        }


def run_heldout(
    clips: Sequence[Clip | str | Path],
    heldout: Clip | str | Path,
    camera: CameraSpec | SceneView,
    *,
    warmup: float = 0.25,
    rest_frames: int = 10,
    start_evals: int = 400,
    seed: int = 0,
    **fit,
) -> HeldOutClip:
    """Calibrate on ``clips`` (:func:`run_object`), then predict the ``heldout`` clip of the
    same object: its start is fitted on its first ``warmup`` fraction with the physics
    fixed, the rest of it is a pure prediction (:func:`~real2sim.validate.predict_heldout`).
    The same is done with the scene's default physics, the number to beat.
    ``fit`` goes to :func:`run_object`."""
    held = heldout if isinstance(heldout, Clip) else Clip.open(heldout)
    obj = run_object(clips, camera, rest_frames=rest_frames, seed=seed, **fit)
    if held.meta.scene != obj.clips[0].meta.scene:
        raise ValueError(f"held-out clip is a {held.meta.scene}, the others a {obj.clips[0].meta.scene}")
    if any(c.path.resolve() == held.path.resolve() for c in obj.clips):
        raise ValueError(f"{held.path.name} is among the clips it would be calibrated on")
    scene = held.scene()
    track, start, _, size = _track_clip(held, rest_frames)
    free = list(held.meta.free)
    if TIME_OFFSET not in free:
        free.append(TIME_OFFSET)
    times = _release_times(held, start, len(track.raw))
    meta = held.meta
    problem = make_problem(track, meta.fps, scene, camera, free, meta.known, size, fit.get("loss", "position"), meta.target, times)
    physics = obj.physics
    defaults = {s.name: s.default for s in scene.params if s.name in physics}
    kw = dict(warmup=warmup, max_evals=start_evals, seed=seed)
    return HeldOutClip(held, obj.clips, start, predict_heldout(problem, physics, **kw), predict_heldout(problem, defaults, **kw))


def heldout_session(
    folder: str | Path, camera: CameraSpec | SceneView | None = None, *, min_clips: int = 3, **fit
) -> list[HeldOutClip]:
    """Leave-one-out held-out validation of a recorded session: every object with
    ``min_clips`` or more clips has each clip predicted in turn by physics calibrated on
    the object's others (:func:`run_heldout`), and ``heldout.json`` is written next to
    that clip's ``clip.json``. Clips naming no object, or objects with too few clips,
    are skipped. The camera defaults to the session's ``view.json``."""
    if min_clips < 2:
        raise ValueError("a held-out clip needs at least one other clip to calibrate on")
    folder = Path(folder)
    if camera is None:
        camera = SceneView.load(folder / "view.json")
    groups: dict[str, list[Clip]] = {}
    for c in find_clips(folder):
        if c.meta.object:
            groups.setdefault(c.meta.object, []).append(c)
    results = []
    for group in groups.values():
        if len(group) < min_clips:
            continue
        for held in group:
            res = run_heldout([c for c in group if c is not held], held, camera, **fit)
            (held.path / "heldout.json").write_text(json.dumps(res.to_dict(), indent=2) + "\n")
            results.append(res)
    return results
