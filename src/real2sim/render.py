"""Offscreen synthetic videos with a known pinhole camera.

The camera model matches MuJoCo's: the camera looks along its local -z axis, x points
right and y up in the image. With image size (W, H) and vertical field of view ``fovy``
the focal length in pixels is ``f = (H / 2) / tan(fovy / 2)`` and the principal point
is the image centre. Pixel coordinates (u, v) have the origin at the top-left corner,
v pointing down, and pixel centres at integer + 0.5.

Rendering needs an OpenGL backend: set ``MUJOCO_GL=egl`` (GPU-less EGL works on most
Linux machines) or ``MUJOCO_GL=osmesa`` before importing mujoco.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import mujoco
import numpy as np

from .scenes import CameraSpec, Scene, Trajectory


def intrinsics(camera: CameraSpec, width: int, height: int) -> np.ndarray:
    """3x3 intrinsic matrix K (square pixels, centred principal point)."""
    f = 0.5 * height / math.tan(math.radians(camera.fovy) / 2)
    return np.array([[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]])


def world_to_camera(camera: CameraSpec, points: np.ndarray) -> np.ndarray:
    """Points (..., 3) in world frame -> MuJoCo camera frame (x right, y up, z backwards)."""
    R = camera.rotation()
    return (np.asarray(points, float) - np.asarray(camera.pos, float)) @ R


def project(camera: CameraSpec, points: np.ndarray, width: int, height: int) -> np.ndarray:
    """Project world points (..., 3) to pixel coordinates (..., 2). Points must be in front."""
    pc = world_to_camera(camera, points)
    depth = -pc[..., 2]
    if np.any(depth <= 0):
        raise ValueError("point behind the camera")
    K = intrinsics(camera, width, height)
    u = K[0, 2] + K[0, 0] * pc[..., 0] / depth
    v = K[1, 2] - K[1, 1] * pc[..., 1] / depth
    return np.stack([u, v], axis=-1)


def back_project_to_plane(
    camera: CameraSpec, pixels: np.ndarray, width: int, height: int, plane_normal, plane_offset: float
) -> np.ndarray:
    """Intersect the viewing rays of ``pixels`` (..., 2) with the plane n.x = d (world frame)."""
    pixels = np.asarray(pixels, float)
    K = intrinsics(camera, width, height)
    x = (pixels[..., 0] - K[0, 2]) / K[0, 0]
    y = -(pixels[..., 1] - K[1, 2]) / K[1, 1]
    dirs_cam = np.stack([x, y, -np.ones_like(x)], axis=-1)
    dirs = dirs_cam @ camera.rotation().T
    n = np.asarray(plane_normal, float)
    origin = np.asarray(camera.pos, float)
    s = (plane_offset - origin @ n) / (dirs @ n)
    return origin + s[..., None] * dirs


def render_trajectory(
    scene: Scene,
    traj: Trajectory,
    camera: CameraSpec | None = None,
    width: int = 320,
    height: int = 240,
    params: Mapping[str, float] | None = None,
    marker_rgba: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Replay a trajectory's states through the renderer. Returns uint8 frames (N, H, W, 3).

    ``marker_rgba`` repaints the red marker material (e.g. a plain white ball, to test
    trackers that don't use the colour)."""
    camera = camera or scene.default_camera
    model = mujoco.MjModel.from_xml_string(scene.xml(params or traj.params, cameras=[camera]))
    if marker_rgba is not None:
        model.mat_rgba[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "marker")] = marker_rgba
    data = mujoco.MjData(model)
    frames = np.empty((len(traj.t), height, width, 3), dtype=np.uint8)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for i, q in enumerate(traj.qpos):
            data.qpos[:] = q
            data.time = traj.t[i]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera.name)
            frames[i] = renderer.render()
    return frames


def synthetic_video(
    scene: Scene,
    params: Mapping[str, float] | None = None,
    duration: float | None = None,
    fps: float = 30.0,
    camera: CameraSpec | None = None,
    width: int = 320,
    height: int = 240,
    marker_rgba: tuple[float, float, float, float] | None = None,
    target: str | None = None,
) -> tuple[np.ndarray, Trajectory, np.ndarray]:
    """Simulate with known parameters and render. Returns (frames, trajectory, true pixels
    of ``target``, the scene's tracked point by default)."""
    camera = camera or scene.default_camera
    traj = scene.rollout(params, duration=duration, fps=fps, target=target)
    frames = render_trajectory(scene, traj, camera, width, height, marker_rgba=marker_rgba)
    pixels = project(camera, traj.pos, width, height)
    return frames, traj, pixels


def save_gif(frames: np.ndarray, path: str | Path, fps: float = 30.0, every: int = 1) -> Path:
    """Write frames to an animated GIF (Pillow). ``every`` subsamples frames to keep files small."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f) for f in frames[::every]]
    duration_ms = int(round(1000.0 * every / fps))
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=duration_ms, loop=0, optimize=True)
    return path
