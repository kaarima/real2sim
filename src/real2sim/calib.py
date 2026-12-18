"""Camera calibration from a checkerboard, implemented from scratch (Zhang's method).

A phone camera is not the ideal pinhole of :class:`~real2sim.scenes.CameraSpec`: its
principal point is a few pixels off centre and the lens bends straight lines (radial
distortion). This module estimates the real camera from views of a flat checkerboard
and then maps tracked pixels into the ideal camera that the simulator uses.

Conventions (same as OpenCV, so results can be compared with ``cv2.calibrateCamera``):

* camera frame: x right, y down, z forward (into the scene);
* a board pose (R, t) maps board points to the camera: ``X_cam = R @ X_board + t``;
* board points lie in the board's z = 0 plane, in metres;
* distortion (k1, k2, p1, p2): radial ``1 + k1 r^2 + k2 r^4`` and tangential p1, p2 on
  normalised coordinates, as in OpenCV's 4-coefficient model.

Steps of :func:`calibrate`:

1. one homography per view (normalised DLT, :func:`homography`);
2. closed-form intrinsics from all homographies (:func:`intrinsics_from_homographies`);
3. one pose per view from its homography (:func:`pose_from_homography`);
4. Levenberg-Marquardt on all reprojection errors (intrinsics, distortion, poses).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .render import intrinsics as render_intrinsics
from .scenes import CameraSpec


# -- rotations ----------------------------------------------------------------------


def rotvec_to_matrix(rvec) -> np.ndarray:
    """Rodrigues' formula: axis-angle vector (3,) -> rotation matrix (3, 3)."""
    r = np.asarray(rvec, float)
    theta = np.linalg.norm(r)
    if theta < 1e-12:
        kx, ky, kz = r
        return np.eye(3) + np.array([[0, -kz, ky], [kz, 0, -kx], [-ky, kx, 0]])
    k = r / theta
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * Kx + (1 - np.cos(theta)) * (Kx @ Kx)


def matrix_to_rotvec(R) -> np.ndarray:
    """Inverse of :func:`rotvec_to_matrix` (angle in [0, pi])."""
    R = np.asarray(R, float)
    cos = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    theta = np.arccos(cos)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-8:
        return w / 2
    if np.pi - theta < 1e-6:  # near 180 degrees: axis from the symmetric part
        B = (R + np.eye(3)) / 2
        axis = np.sqrt(np.clip(np.diag(B), 0, None))
        i = int(np.argmax(axis))
        axis = B[:, i] / np.sqrt(B[i, i])
        return theta * axis / np.linalg.norm(axis)
    return theta * w / (2 * np.sin(theta))


def nearest_rotation(M) -> np.ndarray:
    """Closest rotation matrix to ``M`` in the Frobenius norm (via SVD)."""
    U, _, Vt = np.linalg.svd(np.asarray(M, float))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


# -- homographies ---------------------------------------------------------------------


def _similarity_normaliser(pts: np.ndarray) -> np.ndarray:
    """3x3 T moving the centroid to 0 and the mean distance to sqrt(2) (Hartley)."""
    c = pts.mean(axis=0)
    d = np.mean(np.linalg.norm(pts - c, axis=1))
    s = np.sqrt(2) / d if d > 0 else 1.0
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def _apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    return ph[:, :2] / ph[:, 2:]


def homography(src, dst) -> np.ndarray:
    """H (3x3, H[2,2] = 1) with dst ~ H @ src, from >= 4 point pairs (normalised DLT)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 4 or src.shape != dst.shape:
        raise ValueError("need >= 4 matching 2D points")
    Ts, Td = _similarity_normaliser(src), _similarity_normaliser(dst)
    s, d = _apply_h(Ts, src), _apply_h(Td, dst)
    n = len(s)
    A = np.zeros((2 * n, 9))
    A[0::2, 0:2], A[0::2, 2] = s, 1
    A[0::2, 6:8], A[0::2, 8] = -d[:, :1] * s, -d[:, 0]
    A[1::2, 3:5], A[1::2, 5] = s, 1
    A[1::2, 6:8], A[1::2, 8] = -d[:, 1:] * s, -d[:, 1]
    Hn = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


# -- Zhang's closed form --------------------------------------------------------------


def _v(H: np.ndarray, i: int, j: int) -> np.ndarray:
    hi, hj = H[:, i], H[:, j]
    return np.array(
        [
            hi[0] * hj[0],
            hi[0] * hj[1] + hi[1] * hj[0],
            hi[1] * hj[1],
            hi[2] * hj[0] + hi[0] * hj[2],
            hi[2] * hj[1] + hi[1] * hj[2],
            hi[2] * hj[2],
        ]
    )


def intrinsics_from_homographies(Hs, image_size=None, zero_skew: bool = True) -> np.ndarray:
    """Closed-form K from board->image homographies of >= 3 views (Zhang 2000).

    Each view gives two linear constraints on B = K^-T K^-1 (the image of the absolute
    conic) because the first two columns of R are orthonormal. ``zero_skew`` adds the
    constraint B12 = 0, which phone cameras satisfy. With ``image_size`` = (W, H) the
    homographies are first expressed in a normalised image frame (centre 0, size ~2),
    which keeps the linear system well conditioned.
    """
    Hs = [np.asarray(H, float) for H in Hs]
    if len(Hs) < 3 - int(zero_skew):
        raise ValueError("need at least 3 views (2 with zero skew)")
    N = np.eye(3)
    if image_size is not None:
        w, h = image_size
        s = 2.0 / (w + h)
        N = np.array([[s, 0, -s * w / 2], [0, s, -s * h / 2], [0, 0, 1.0]])
    rows = []
    for H in Hs:
        Hn = N @ H
        Hn = Hn / np.linalg.norm(Hn)
        rows += [_v(Hn, 0, 1), _v(Hn, 0, 0) - _v(Hn, 1, 1)]
    if zero_skew:
        rows.append(np.array([0, 1.0, 0, 0, 0, 0]))
    _, sv, Vt = np.linalg.svd(np.asarray(rows))
    if sv[-2] < 1e-9 * sv[0]:  # more than one solution: views do not constrain K
        raise ValueError("degenerate views: tilt the board differently between views")
    b = Vt[-1]
    B11, B12, B22, B13, B23, B33 = b
    if B11 < 0:
        B11, B12, B22, B13, B23, B33 = -b
    den = B11 * B22 - B12**2
    if abs(den) < 1e-300:
        raise ValueError("degenerate views: tilt the board differently between views")
    v0 = (B12 * B13 - B11 * B23) / den
    lam = B33 - (B13**2 + v0 * (B12 * B13 - B11 * B23)) / B11
    if lam / B11 <= 0 or lam * B11 / den <= 0:
        raise ValueError("degenerate views: board orientations too similar")
    alpha = np.sqrt(lam / B11)
    beta = np.sqrt(lam * B11 / den)
    gamma = -B12 * alpha**2 * beta / lam
    u0 = gamma * v0 / beta - B13 * alpha**2 / lam
    Kn = np.array([[alpha, gamma, u0], [0, beta, v0], [0, 0, 1.0]])
    K = np.linalg.inv(N) @ Kn
    return K / K[2, 2]


def pose_from_homography(K, H) -> tuple[np.ndarray, np.ndarray]:
    """Board pose (R, t) from K and the board->image homography of one view."""
    A = np.linalg.inv(K) @ np.asarray(H, float)
    lam = 2.0 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    if A[2, 2] * lam < 0:  # the board must be in front of the camera (t_z > 0)
        lam = -lam
    r1, r2, t = lam * A[:, 0], lam * A[:, 1], lam * A[:, 2]
    R = nearest_rotation(np.c_[r1, r2, np.cross(r1, r2)])
    return R, t


def board_points(pattern: tuple[int, int], square: float) -> np.ndarray:
    """Inner-corner positions (cols*rows, 3) of a checkerboard, row by row, z = 0.

    ``pattern`` is (columns, rows) of inner corners, like OpenCV's ``patternSize``.
    """
    cols, rows = pattern
    xs, ys = np.meshgrid(np.arange(cols), np.arange(rows))
    return np.c_[xs.ravel() * square, ys.ravel() * square, np.zeros(cols * rows)]


# -- lens distortion ------------------------------------------------------------------


def distort(xy, dist) -> np.ndarray:
    """Apply (k1, k2, p1, p2) distortion to normalised coordinates (..., 2)."""
    xy = np.asarray(xy, float)
    k1, k2, p1, p2 = dist
    x, y = xy[..., 0], xy[..., 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([xd, yd], axis=-1)


def undistort(xy_d, dist, iterations: int = 30) -> np.ndarray:
    """Invert :func:`distort` by fixed-point iteration (converges for phone-sized k)."""
    xy_d = np.asarray(xy_d, float)
    k1, k2, p1, p2 = dist
    xy = xy_d.copy()
    for _ in range(iterations):
        x, y = xy[..., 0], xy[..., 1]
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        xy = np.stack([(xy_d[..., 0] - dx) / radial, (xy_d[..., 1] - dy) / radial], axis=-1)
    return xy


def project_points(X, R, t, K, dist=(0.0, 0.0, 0.0, 0.0)) -> np.ndarray:
    """Board/world points (N, 3) -> distorted pixels (N, 2) for pose (R, t)."""
    Xc = np.asarray(X, float) @ np.asarray(R).T + np.asarray(t)
    xy = distort(Xc[:, :2] / Xc[:, 2:], dist)
    return np.c_[K[0, 0] * xy[:, 0] + K[0, 1] * xy[:, 1] + K[0, 2], K[1, 1] * xy[:, 1] + K[1, 2]]


# -- full calibration -----------------------------------------------------------------

INTRINSIC_NAMES = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2")


@dataclass
class CameraCalibration:
    """A calibrated camera: intrinsics K, distortion (k1, k2, p1, p2) and image size."""

    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]
    rms: float = float("nan")  # reprojection error over all corners, pixels
    std: dict[str, float] = field(default_factory=dict)  # 1-sigma of each intrinsic
    rvecs: list[np.ndarray] = field(default_factory=list)  # board pose per view
    tvecs: list[np.ndarray] = field(default_factory=list)
    view_rms: list[float] = field(default_factory=list)

    @property
    def fovy(self) -> float:
        """Vertical field of view (degrees) of the undistorted camera."""
        return float(np.degrees(2 * np.arctan(0.5 * self.image_size[1] / self.K[1, 1])))

    def normalised(self, pixels) -> np.ndarray:
        """Distorted pixels (..., 2) -> undistorted normalised coordinates (x/z, y/z)."""
        p = np.asarray(pixels, float)
        fx, s, cx = self.K[0]
        fy, cy = self.K[1, 1], self.K[1, 2]
        y = (p[..., 1] - cy) / fy
        x = (p[..., 0] - cx - s * y) / fx
        return undistort(np.stack([x, y], axis=-1), self.dist)

    def undistort_pixels(self, pixels) -> np.ndarray:
        """Distorted pixels -> where an ideal lens with the same K would have put them."""
        xy = self.normalised(pixels)
        return np.stack([self.K[0, 0] * xy[..., 0] + self.K[0, 2], self.K[1, 1] * xy[..., 1] + self.K[1, 2]], axis=-1)

    def board_pose(self, object_points, image_points) -> tuple[np.ndarray, np.ndarray, float]:
        """Pose (R, t) of a board in one image with the intrinsics fixed, and its rms (px)."""
        X = np.asarray(object_points, float)
        xy = self.normalised(image_points)
        R, t = pose_from_homography(np.eye(3), homography(X[:, :2], xy))
        x0 = np.r_[matrix_to_rotvec(R), t]

        def residual(p):
            return (project_points(X, rotvec_to_matrix(p[:3]), p[3:], self.K, self.dist) - image_points).ravel()

        p, _, _ = _levenberg_marquardt(residual, x0, lambda p: _fd_jacobian(residual, p))
        r = residual(p)
        return rotvec_to_matrix(p[:3]), p[3:], float(np.sqrt(np.mean(r**2) * 2))

    def to_dict(self) -> dict:
        return {
            "K": self.K.tolist(),
            "dist": list(map(float, self.dist)),
            "image_size": list(self.image_size),
            "rms": self.rms,
            "std": self.std,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CameraCalibration":
        return cls(
            K=np.asarray(d["K"], float),
            dist=np.asarray(d["dist"], float),
            image_size=tuple(d["image_size"]),
            rms=d.get("rms", float("nan")),
            std=dict(d.get("std", {})),
        )

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path) -> "CameraCalibration":
        return cls.from_dict(json.loads(Path(path).read_text()))


def _fd_jacobian(residual, p: np.ndarray, cols=None) -> np.ndarray:
    """Central-difference Jacobian of ``residual`` w.r.t. ``p[cols]`` (all by default)."""
    cols = range(p.size) if cols is None else cols
    out = []
    for i in cols:
        h = 1e-6 * max(abs(p[i]), 1.0)
        e = np.zeros_like(p)
        e[i] = h
        out.append((residual(p + e) - residual(p - e)) / (2 * h))
    return np.stack(out, axis=1)


def _levenberg_marquardt(residual, x0, jacobian, max_iter: int = 100, tol: float = 1e-12):
    """Plain LM with multiplicative damping on the diagonal of J^T J (Marquardt)."""
    x = np.asarray(x0, float).copy()
    r = residual(x)
    cost = r @ r
    lam = 1e-3
    J = jacobian(x)
    for _ in range(max_iter):
        A = J.T @ J
        g = J.T @ r
        improved = False
        while lam < 1e12:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            r_new = residual(x + step)
            cost_new = r_new @ r_new
            if cost_new < cost:
                improved = True
                break
            lam *= 10
        if not improved:
            break
        rel = (cost - cost_new) / max(cost, 1e-300)
        x, r, cost = x + step, r_new, cost_new
        lam = max(lam / 10, 1e-12)
        if rel < tol or np.linalg.norm(step) < tol * (np.linalg.norm(x) + tol):
            break
        J = jacobian(x)
    return x, r, J


def calibrate(object_points, image_points, image_size, fix_distortion: bool = False) -> CameraCalibration:
    """Zhang's calibration from >= 3 views of a planar target.

    ``object_points``: (N, 3) board corners (z = 0), shared by all views, or one array
    per view. ``image_points``: one (N, 2) array of detected pixels per view.
    """
    views = [np.asarray(p, float) for p in image_points]
    objs = object_points if isinstance(object_points, (list, tuple)) else [object_points] * len(views)
    objs = [np.asarray(X, float) for X in objs]
    if len(views) < 3:
        raise ValueError("need at least 3 views of the board")
    if np.any([np.abs(X[:, 2]).max() > 1e-9 for X in objs]):
        raise ValueError("board points must have z = 0")

    Hs = [homography(X[:, :2], p) for X, p in zip(objs, views)]
    K0 = intrinsics_from_homographies(Hs, image_size=image_size)
    poses = [pose_from_homography(K0, H) for H in Hs]
    n_int = 4 if fix_distortion else 8
    x0 = np.r_[K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2], np.zeros(n_int - 4)]
    for R, t in poses:
        x0 = np.r_[x0, matrix_to_rotvec(R), t]

    sizes = [2 * len(p) for p in views]
    starts = np.cumsum([0] + sizes)

    def unpack(x):
        K = np.array([[x[0], 0, x[2]], [0, x[1], x[3]], [0, 0, 1.0]])
        dist = np.r_[x[4:n_int], np.zeros(8 - n_int)]
        return K, dist

    def view_residual(x, i):
        K, dist = unpack(x)
        p = x[n_int + 6 * i : n_int + 6 * i + 6]
        return (project_points(objs[i], rotvec_to_matrix(p[:3]), p[3:], K, dist) - views[i]).ravel()

    def residual(x):
        return np.concatenate([view_residual(x, i) for i in range(len(views))])

    def jacobian(x):
        # intrinsics touch every residual; a view's pose only touches its own block
        J = np.zeros((starts[-1], x.size))
        J[:, :n_int] = _fd_jacobian(residual, x, range(n_int))
        for i in range(len(views)):
            cols = range(n_int + 6 * i, n_int + 6 * i + 6)
            J[starts[i] : starts[i + 1], n_int + 6 * i : n_int + 6 * i + 6] = _fd_jacobian(
                lambda xx: view_residual(xx, i), x, cols
            )
        return J

    x, r, J = _levenberg_marquardt(residual, x0, jacobian, max_iter=200)
    K, dist = unpack(x)
    dof = max(r.size - x.size, 1)
    sigma2 = (r @ r) / dof
    try:
        cov = np.linalg.inv(J.T @ J) * sigma2
        std = {name: float(np.sqrt(cov[i, i])) for i, name in enumerate(INTRINSIC_NAMES[:n_int])}
    except np.linalg.LinAlgError:
        std = {}
    view_rms = [float(np.sqrt(np.mean(r[starts[i] : starts[i + 1]] ** 2) * 2)) for i in range(len(views))]
    return CameraCalibration(
        K=K,
        dist=dist[:4],
        image_size=tuple(int(v) for v in image_size),
        rms=float(np.sqrt(np.mean(r**2) * 2)),
        std=std,
        rvecs=[x[n_int + 6 * i : n_int + 6 * i + 3].copy() for i in range(len(views))],
        tvecs=[x[n_int + 6 * i + 3 : n_int + 6 * i + 6].copy() for i in range(len(views))],
        view_rms=view_rms,
    )


# -- checkerboard images: synthetic renderer and detector -----------------------------


_RAY_CACHE: dict = {}


def _pixel_rays(cam: CameraCalibration, supersample: int) -> np.ndarray:
    """Viewing rays (H*ss, W*ss, 3) through sub-pixel centres; cached per camera.

    Undistorting a full image is the slow part of rendering and does not depend on
    the board pose, so it is done once per camera.
    """
    key = (cam.K.tobytes(), np.asarray(cam.dist, float).tobytes(), tuple(cam.image_size), supersample)
    if key not in _RAY_CACHE:
        w, h = cam.image_size
        o = (np.arange(supersample) + 0.5) / supersample - 0.5
        u = (np.arange(w)[:, None] + 0.5 + o[None, :]).ravel()
        v = (np.arange(h)[:, None] + 0.5 + o[None, :]).ravel()
        uu, vv = np.meshgrid(u, v)
        # pixel centres are at integer + 0.5 in the renderer, at integers for OpenCV corners
        xy = cam.normalised(np.stack([uu - 0.5, vv - 0.5], axis=-1))
        _RAY_CACHE.clear()  # keep one camera: a full ray grid is tens of MB
        _RAY_CACHE[key] = np.concatenate([xy, np.ones(xy.shape[:-1] + (1,))], axis=-1)
    return _RAY_CACHE[key]


def render_checkerboard(
    cam: CameraCalibration,
    R,
    t,
    pattern: tuple[int, int] = (9, 6),
    square: float = 0.025,
    supersample: int = 2,
    background: float = 0.45,
) -> np.ndarray:
    """Grey uint8 image (H, W) of a printed checkerboard seen by a distorted camera.

    The board has ``pattern`` inner corners (so cols+1 x rows+1 squares) and a white
    margin of one square, like a sheet printed for calibration. Each pixel is the mean
    of ``supersample``^2 rays, which gives the soft edges a real camera produces.
    """
    w, h = cam.image_size
    R, t = np.asarray(R, float), np.asarray(t, float)
    cols, rows = pattern
    d = _pixel_rays(cam, supersample)
    n = R[:, 2]
    s = (n @ t) / (d @ n)
    Xb = (s[..., None] * d - t) @ R  # board coordinates
    bx, by = Xb[..., 0] / square, Xb[..., 1] / square
    img = np.full(bx.shape, background)
    sheet = (bx >= -2) & (bx <= cols + 1) & (by >= -2) & (by <= rows + 1) & (s > 0)
    squares = (bx >= -1) & (bx < cols) & (by >= -1) & (by < rows) & sheet
    img[sheet] = 0.95
    black = (np.floor(bx).astype(int) + np.floor(by).astype(int)) % 2 == 0
    img[squares & black] = 0.08
    img = img.reshape(h, supersample, w, supersample).mean(axis=(1, 3))
    return np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)


def detect_corners(image, pattern: tuple[int, int] = (9, 6)) -> np.ndarray | None:
    """Inner corners (cols*rows, 2) of a checkerboard in an image, or None (OpenCV).

    Detection is the one step done with OpenCV; everything after it is from scratch.
    OpenCV may list the corners starting from either end of the board, so the order
    is fixed here: the first corner is the one nearer the image's top-left.
    """
    import cv2

    gray = np.asarray(image)
    if gray.ndim == 3:
        gray = cv2.cvtColor(np.ascontiguousarray(gray), cv2.COLOR_RGB2GRAY)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, tuple(pattern), flags=flags)
    if not ok:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria).reshape(-1, 2).astype(float)
    if corners[0].sum() > corners[-1].sum():
        corners = corners[::-1].copy()
    return corners


def calibrate_from_video(
    path, pattern: tuple[int, int] = (9, 6), square: float = 0.025, max_views: int = 25, step: int = 10
) -> CameraCalibration:
    """Calibrate from a clip of a checkerboard moved in front of the camera.

    Looks at every ``step``-th frame (streamed, so long 4K clips fit in memory), keeps
    the frames where the board is found and uses up to ``max_views`` of them, spread
    evenly over the clip. Views with a reprojection error far above the rest (motion
    blur, wrong corner order) are dropped and the calibration is run again.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    found, size, i = [], None, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            size = (bgr.shape[1], bgr.shape[0])
            corners = detect_corners(bgr[..., ::-1], pattern)
            if corners is not None:
                found.append(corners)
        i += 1
    cap.release()
    if len(found) < 3:
        raise ValueError(f"board found in only {len(found)} frames of {path}; need >= 3")
    keep = np.unique(np.linspace(0, len(found) - 1, min(max_views, len(found))).round().astype(int))
    views = [found[k] for k in keep]
    X = board_points(pattern, square)
    cam = calibrate(X, views, size)
    bad = np.asarray(cam.view_rms) > max(3 * np.median(cam.view_rms), 1.0)
    if bad.any() and (~bad).sum() >= 3:
        cam = calibrate(X, [v for v, b in zip(views, bad) if not b], size)
    return cam


# -- from the real camera to the simulator's camera -----------------------------------

_CV_TO_MJ = np.diag([1.0, -1.0, -1.0])  # OpenCV camera axes -> MuJoCo camera axes


@dataclass
class SceneView:
    """Where the real camera sits in the scene's world frame, and how its pixels map
    into the ideal camera (:class:`CameraSpec`) that the simulator renders and projects.

    ``CameraSpec`` is a distortion-free pinhole with a centred principal point and no
    roll. A phone camera has all three. Because the camera centre is the same, the
    mapping between the two images is exact: undistort, turn the ray into the ideal
    camera's frame (a pure rotation about the optical axis) and project again.

    Pixel coordinates here follow the tracker and ``render.project``: pixel centres at
    integer + 0.5. Calibration pixels (OpenCV) have centres at integers.
    """

    camera: CameraSpec
    calib: CameraCalibration
    R_wc: np.ndarray  # world-from-camera rotation, OpenCV camera axes

    @property
    def image_size(self) -> tuple[int, int]:
        return tuple(self.calib.image_size)

    @property
    def roll(self) -> float:
        """Camera roll about the optical axis (degrees) that the mapping removes;
        positive when the phone is turned clockwise, seen from behind it."""
        R_rel = (self.camera.rotation() @ _CV_TO_MJ).T @ self.R_wc
        return float(np.degrees(np.arctan2(R_rel[1, 0], R_rel[0, 0])))

    def to_sim_pixels(self, pixels) -> np.ndarray:
        """Pixels of the real video (..., 2) -> pixels of ``camera``. NaNs pass through."""
        p = np.asarray(pixels, float)
        xy = self.calib.normalised(p - 0.5)
        d_cv = np.concatenate([xy, np.ones(xy.shape[:-1] + (1,))], axis=-1)
        d = d_cv @ (self.camera.rotation().T @ self.R_wc).T  # in MuJoCo camera axes
        w, h = self.image_size
        K = render_intrinsics(self.camera, w, h)
        depth = -d[..., 2]
        return np.stack([K[0, 2] + K[0, 0] * d[..., 0] / depth, K[1, 2] - K[1, 1] * d[..., 1] / depth], axis=-1)

    def to_dict(self) -> dict:
        c = self.camera
        return {
            "camera": {"name": c.name, "pos": list(c.pos), "lookat": list(c.lookat), "fovy": c.fovy},
            "calib": self.calib.to_dict(),
            "R_wc": np.asarray(self.R_wc).tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SceneView":
        c = d["camera"]
        camera = CameraSpec(name=c["name"], pos=tuple(c["pos"]), lookat=tuple(c["lookat"]), fovy=float(c["fovy"]))
        return cls(camera=camera, calib=CameraCalibration.from_dict(d["calib"]), R_wc=np.asarray(d["R_wc"], float))

    def save(self, path) -> None:
        """Write the view (e.g. ``view.json`` next to a session's clips)."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path) -> "SceneView":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def ideal(cls, camera: CameraSpec, image_size: tuple[int, int]) -> "SceneView":
        """The view of a camera that *is* the simulator's camera (no lens, no roll):
        pixels map to themselves. Useful for synthetic clips."""
        w, h = image_size
        K = render_intrinsics(camera, w, h)
        K[:2, 2] -= 0.5  # calibration pixels have their centres at integers
        calib = CameraCalibration(K=K, dist=np.zeros(4), image_size=(int(w), int(h)))
        return cls(camera=camera, calib=calib, R_wc=camera.rotation() @ _CV_TO_MJ)

    def to_video_pixels(self, pixels) -> np.ndarray:
        """Inverse of :meth:`to_sim_pixels` (e.g. to draw a simulated track on the video)."""
        p = np.asarray(pixels, float)
        w, h = self.image_size
        K = render_intrinsics(self.camera, w, h)
        a = (p[..., 0] - K[0, 2]) / K[0, 0]
        b = -(p[..., 1] - K[1, 2]) / K[1, 1]
        d_mj = np.stack([a, b, -np.ones_like(a)], axis=-1)
        d_cv = d_mj @ (self.R_wc.T @ self.camera.rotation()).T
        xy = distort(d_cv[..., :2] / d_cv[..., 2:], self.calib.dist)
        Kc = self.calib.K
        u = Kc[0, 0] * xy[..., 0] + Kc[0, 1] * xy[..., 1] + Kc[0, 2]
        v = Kc[1, 1] * xy[..., 1] + Kc[1, 2]
        return np.stack([u, v], axis=-1) + 0.5


def _scene_view(calib: CameraCalibration, R_wc: np.ndarray, pos, look_distance: float, name: str) -> SceneView:
    pos = np.asarray(pos, float)
    w, h = calib.image_size
    fovy = float(np.degrees(2 * np.arctan(0.5 * h / calib.K[1, 1])))
    lookat = pos + look_distance * R_wc[:, 2]
    spec = CameraSpec(name=name, pos=tuple(map(float, pos)), lookat=tuple(map(float, lookat)), fovy=fovy)
    return SceneView(camera=spec, calib=calib, R_wc=np.asarray(R_wc, float))


def upright_board(top_left, plane_y: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Board-to-world transform (R_wb, p_wb) for a board standing upright in the
    scene's plane of motion (y = ``plane_y``), seen from the -y side.

    ``top_left`` = (x, z) of the first inner corner (the top-left one in the image), in
    metres in the scene's world frame. Board x runs along world +x, board y down (-z).
    """
    x, z = top_left
    R_wb = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # columns: board x, y, z in world
    return R_wb, np.array([x, plane_y, z], float)


def view_from_board(
    calib: CameraCalibration, R_board, t_board, board_to_world: tuple[np.ndarray, np.ndarray], name: str = "cam"
) -> SceneView:
    """Scene view from the pose (R, t) of a board whose place in the world is known."""
    R_wb, p_wb = (np.asarray(a, float) for a in board_to_world)
    R_board, t_board = np.asarray(R_board, float), np.asarray(t_board, float)
    R_wc = R_wb @ R_board.T
    pos = p_wb - R_wc @ t_board
    return _scene_view(calib, R_wc, pos, float(np.linalg.norm(t_board)), name)


def view_from_ruler(
    p_a, p_b, a_world, b_world, image_size, fovy: float, plane_y: float = 0.0, name: str = "cam"
) -> SceneView:
    """Scene view without a checkerboard, from two marks of known position in the plane
    of motion (e.g. the ends of a ruler) and the phone's vertical field of view.

    Assumes the phone looks straight at the plane (no tilt) and an ideal lens; roll is
    allowed. The two marks fix scale (hence distance), roll and position: in-plane
    coordinates (x, -z) written as complex numbers map to pixels by z_img = m z + c.
    """
    w, h = image_size
    f = 0.5 * h / np.tan(np.radians(fovy) / 2)
    pa, pb = complex(*p_a), complex(*p_b)
    A, B = complex(a_world[0], -a_world[1]), complex(b_world[0], -b_world[1])
    if A == B or pa == pb:
        raise ValueError("the two marks must be distinct")
    m = (pb - pa) / (B - A)
    c = pa - m * A
    distance = f / abs(m)
    centre = (complex(w / 2, h / 2) - c) / m  # plane point seen at the image centre
    ex, ey = 1 / m, 1j / m  # image x and y directions, in plane coordinates
    x_axis = np.array([ex.real, 0.0, -ex.imag]) / abs(ex)
    y_axis = np.array([ey.real, 0.0, -ey.imag]) / abs(ey)
    R_wc = np.c_[x_axis, y_axis, np.cross(x_axis, y_axis)]
    if R_wc[1, 2] < 0:
        raise ValueError("marks appear mirrored: check that a_world/b_world match p_a/p_b")
    K = np.array([[f, 0, w / 2 - 0.5], [0, f, h / 2 - 0.5], [0, 0, 1.0]])
    ideal = CameraCalibration(K=K, dist=np.zeros(4), image_size=(int(w), int(h)))
    pos = np.array([centre.real, plane_y - distance, -centre.imag])
    return _scene_view(ideal, R_wc, pos, distance, name)
