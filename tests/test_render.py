import numpy as np
import pytest

from real2sim.render import back_project_to_plane, intrinsics, project, save_gif, synthetic_video
from real2sim.scenes import CameraSpec, get_scene


def _can_render():
    try:
        import mujoco

        m = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        with mujoco.Renderer(m, 8, 8):
            pass
        return True
    except Exception:
        return False


needs_gl = pytest.mark.skipif(not _can_render(), reason="no offscreen OpenGL backend")


def test_projection_of_lookat_point_is_image_centre():
    cam = CameraSpec(pos=(1.0, -2.0, 1.5), lookat=(0.2, 0.3, 0.1), fovy=50)
    uv = project(cam, np.array(cam.lookat), 640, 480)
    assert uv == pytest.approx([320, 240])


def test_camera_axes_are_orthonormal_and_right_handed():
    R = CameraSpec(pos=(0.3, -1.0, 2.0), lookat=(0, 0, 0)).rotation()
    assert R.T @ R == pytest.approx(np.eye(3))
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_up_in_world_is_up_in_image():
    cam = CameraSpec(pos=(0, -2, 0.5), lookat=(0, 0, 0.5))
    low, high = project(cam, np.array([[0, 0, 0.2], [0, 0, 0.8]]), 320, 240)
    assert high[1] < low[1]  # v grows downwards


def test_back_projection_inverts_projection_on_a_plane():
    cam = CameraSpec()
    pts = np.array([[0.1, 0.0, 0.3], [0.7, 0.0, 0.05], [0.4, 0.0, 0.6]])
    uv = project(cam, pts, 320, 240)
    back = back_project_to_plane(cam, uv, 320, 240, plane_normal=(0, 1, 0), plane_offset=0.0)
    assert back == pytest.approx(pts, abs=1e-9)


def test_intrinsics_focal_length():
    K = intrinsics(CameraSpec(fovy=90), 200, 100)
    assert K[0, 0] == pytest.approx(50.0) and K[1, 1] == pytest.approx(50.0)


@needs_gl
@pytest.mark.parametrize("name", ["bouncing_ball", "pendulum", "two_link_arm"])
def test_rendered_red_marker_lands_where_the_camera_model_projects_it(name):
    frames, traj, pixels = synthetic_video(get_scene(name), duration=0.5, fps=10, width=320, height=240)
    assert frames.shape == (6, 240, 320, 3) and frames.dtype == np.uint8
    for img, uv in zip(frames, pixels):
        r, g, b = (img[..., i].astype(int) for i in range(3))
        mask = (r > 150) & (g < 90) & (b < 90)
        assert mask.sum() > 5
        ys, xs = np.nonzero(mask)
        centroid = np.array([xs.mean() + 0.5, ys.mean() + 0.5])
        assert np.linalg.norm(centroid - uv) < 3.0  # pixels


@needs_gl
def test_save_gif(tmp_path):
    frames, _, _ = synthetic_video(get_scene("sliding_block"), duration=0.3, fps=10, width=64, height=48)
    path = save_gif(frames, tmp_path / "a.gif", fps=10)
    assert path.stat().st_size > 0


@needs_gl
def test_marker_can_be_repainted():
    """A plain-coloured ball, for trackers that must not rely on the red marker."""
    frames, _, px = synthetic_video(get_scene("bouncing_ball"), duration=0.1, fps=10, marker_rgba=(0.1, 0.2, 0.9, 1))
    u, v = px[0].astype(int)
    r, g, b = frames[0, v, u].astype(int)
    assert b > r + 60 and b > g + 30
