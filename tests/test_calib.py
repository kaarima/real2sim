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


DIST_TRUE = np.array([0.12, -0.25, 0.001, -0.0008])


def synthetic_views(n=12, noise=0.0, seed=0):
    X = calib.board_points(PATTERN, SQUARE)
    rng = np.random.default_rng(seed + 100)
    views = []
    for R, t in random_poses(n, seed):
        p = calib.project_points(X, R, t, K_TRUE, DIST_TRUE)
        views.append(p + noise * rng.normal(size=p.shape))
    return X, views


def test_undistort_inverts_distort():
    xy = np.random.default_rng(3).uniform(-0.45, 0.45, size=(200, 2))
    assert calib.undistort(calib.distort(xy, DIST_TRUE), DIST_TRUE) == pytest.approx(xy, abs=1e-10)


def test_calibrate_recovers_camera_from_noiseless_views():
    X, views = synthetic_views()
    cam = calib.calibrate(X, views, SIZE)
    assert cam.rms < 1e-4
    assert cam.K == pytest.approx(K_TRUE, rel=1e-5)
    assert cam.dist == pytest.approx(DIST_TRUE, abs=1e-5)


def test_calibrate_with_noise_is_within_its_own_error_bars():
    X, views = synthetic_views(n=15, noise=0.2, seed=4)
    cam = calib.calibrate(X, views, SIZE)
    assert cam.rms == pytest.approx(0.2 * np.sqrt(2), rel=0.1)  # per-axis noise -> point distance
    truth = dict(zip(calib.INTRINSIC_NAMES, [820, 815, 331, 236, *DIST_TRUE]))
    for name, value in zip(calib.INTRINSIC_NAMES, [cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2], *cam.dist]):
        assert abs(value - truth[name]) < 4 * cam.std[name], name


def test_matches_opencv_calibrate_camera():
    cv2 = pytest.importorskip("cv2")
    X, views = synthetic_views(n=10, noise=0.3, seed=5)
    cam = calib.calibrate(X, views, SIZE)
    rms, K_cv, d_cv, _, _ = cv2.calibrateCamera(
        [X.astype(np.float32)] * len(views),
        [v.astype(np.float32).reshape(-1, 1, 2) for v in views],
        SIZE,
        None,
        None,
        flags=cv2.CALIB_FIX_K3,
    )
    assert cam.rms == pytest.approx(rms, rel=1e-3)
    assert cam.K == pytest.approx(K_cv, rel=1e-4, abs=1e-3)
    assert cam.dist == pytest.approx(d_cv.ravel()[:4], abs=1e-4)


def test_board_pose_with_known_intrinsics_and_save_load(tmp_path):
    X, views = synthetic_views(n=4)
    cam = calib.CameraCalibration(K=K_TRUE, dist=DIST_TRUE, image_size=SIZE)
    R_true, t_true = random_poses(4)[2]
    R, t, rms = cam.board_pose(X, views[2])
    assert rms < 1e-6
    assert R == pytest.approx(R_true, abs=1e-8) and t == pytest.approx(t_true, abs=1e-8)
    cam.save(tmp_path / "camera.json")
    again = calib.CameraCalibration.load(tmp_path / "camera.json")
    assert again.K == pytest.approx(cam.K) and again.dist == pytest.approx(cam.dist)
    assert again.fovy == pytest.approx(np.degrees(2 * np.arctan(240 / 815)))


def test_detect_and_calibrate_from_rendered_checkerboards():
    pytest.importorskip("cv2")
    cam_true = calib.CameraCalibration(K=K_TRUE, dist=DIST_TRUE, image_size=SIZE)
    X = calib.board_points(PATTERN, SQUARE)
    views, errors = [], []
    for R, t in random_poses(8, seed=6):
        img = calib.render_checkerboard(cam_true, R, t, PATTERN, SQUARE)
        corners = calib.detect_corners(img, PATTERN)
        assert corners is not None
        truth = calib.project_points(X, R, t, K_TRUE, DIST_TRUE)
        errors.append(np.linalg.norm(corners - truth, axis=1))
        views.append(corners)
    assert np.sqrt(np.mean(np.concatenate(errors) ** 2)) < 0.15  # sub-pixel corners, right order
    cam = calib.calibrate(X, views, SIZE)
    assert cam.K[:2, :2] == pytest.approx(K_TRUE[:2, :2], rel=0.01)
    assert cam.K[:2, 2] == pytest.approx(K_TRUE[:2, 2], abs=3.0)


def test_calibrate_from_video(tmp_path):
    pytest.importorskip("cv2")
    from real2sim.tracking import write_video

    cam_true = calib.CameraCalibration(K=K_TRUE, dist=DIST_TRUE, image_size=SIZE)
    frames = [calib.render_checkerboard(cam_true, R, t, PATTERN, SQUARE) for R, t in random_poses(6, seed=7)]
    frames = np.repeat(np.stack(frames)[..., None], 3, axis=-1)
    write_video(frames, tmp_path / "calib.mp4", fps=30)
    cam = calib.calibrate_from_video(tmp_path / "calib.mp4", PATTERN, SQUARE, step=1)
    assert len(cam.view_rms) >= 5
    assert cam.K[:2, :2] == pytest.approx(K_TRUE[:2, :2], rel=0.02)
