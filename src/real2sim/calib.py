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

import numpy as np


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
