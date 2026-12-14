import numpy as np
import pytest

from real2sim import calib

K_TRUE = np.array([[820.0, 0.0, 331.0], [0.0, 815.0, 236.0], [0.0, 0.0, 1.0]])
SIZE = (640, 480)
PATTERN = (9, 6)
SQUARE = 0.025


def random_poses(n, seed=0):
    """Board poses that keep a 9x6 board (25 mm) well inside a 640x480 view."""
    rng = np.random.default_rng(seed)
    centre = calib.board_points(PATTERN, SQUARE).mean(axis=0)
    poses = []
    for _ in range(n):
        axis = rng.normal(size=3)
        axis[2] *= 0.3  # mostly tilt, little in-plane spin
        angle = rng.uniform(0.25, 0.6)
        R = calib.rotvec_to_matrix(angle * axis / np.linalg.norm(axis))
        t = np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.02, 0.02), rng.uniform(0.45, 0.6)]) - R @ centre
        poses.append((R, t))
    return poses


def project_pinhole(K, R, t, X):
    Xc = X @ R.T + t
    p = Xc @ K.T
    return p[:, :2] / p[:, 2:]


def test_rotvec_roundtrip():
    rng = np.random.default_rng(1)
    for angle in [1e-9, 0.1, 1.0, 2.5, np.pi - 1e-7]:
        axis = rng.normal(size=3)
        r = angle * axis / np.linalg.norm(axis)
        R = calib.rotvec_to_matrix(r)
        assert R.T @ R == pytest.approx(np.eye(3), abs=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)
        assert calib.rotvec_to_matrix(calib.matrix_to_rotvec(R)) == pytest.approx(R, abs=1e-6)


def test_homography_is_exact_on_noiseless_points():
    rng = np.random.default_rng(2)
    H = np.array([[1.2, 0.1, 30.0], [-0.05, 0.9, 12.0], [1e-4, -2e-4, 1.0]])
    src = rng.uniform(0, 200, size=(12, 2))
    dst = calib._apply_h(H, src)
    assert calib.homography(src, dst) == pytest.approx(H, rel=1e-8, abs=1e-10)


def test_zhang_closed_form_recovers_intrinsics_and_poses():
    X = calib.board_points(PATTERN, SQUARE)
    Hs, poses = [], random_poses(6)
    for R, t in poses:
        Hs.append(calib.homography(X[:, :2], project_pinhole(K_TRUE, R, t, X)))
    K = calib.intrinsics_from_homographies(Hs, image_size=SIZE)
    assert K == pytest.approx(K_TRUE, rel=1e-6, abs=1e-6)
    for H, (R_true, t_true) in zip(Hs, poses):
        R, t = calib.pose_from_homography(K, H)
        assert R == pytest.approx(R_true, abs=1e-8)
        assert t == pytest.approx(t_true, abs=1e-8)


def test_closed_form_rejects_parallel_views():
    X = calib.board_points(PATTERN, SQUARE)
    R = np.eye(3)
    Hs = [calib.homography(X[:, :2], project_pinhole(K_TRUE, R, np.array([dx, 0, 0.5]), X)) for dx in (-0.02, 0, 0.02)]
    with pytest.raises(ValueError):
        calib.intrinsics_from_homographies(Hs, image_size=SIZE)
