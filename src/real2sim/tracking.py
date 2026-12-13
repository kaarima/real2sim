"""Colour-marker tracking for controlled videos, implemented with NumPy.

Pipeline per frame:

1. RGB -> HSV (vectorised, no OpenCV needed) and a hue/saturation/value threshold
   that selects the marker colour (default: saturated red, like the sim markers or a
   piece of red tape on a real object).
2. Gate: only mask pixels within ``gate`` pixels of the Kalman-predicted position
   count, which rejects other red things in the scene once the track is locked.
3. Sub-pixel centroid of the gated pixels = measurement.
4. A constant-velocity Kalman filter smooths the track and bridges short dropouts
   (motion blur, occlusion). Frames without a measurement are reported as NaN in
   ``raw`` so the losses can ignore them.

OpenCV is only used (optionally) to read video files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def rgb_to_hsv(img: np.ndarray) -> np.ndarray:
    """uint8 or float RGB (..., 3) -> HSV with H in [0, 360), S and V in [0, 1]."""
    rgb = np.asarray(img, dtype=float)
    if rgb.max(initial=0) > 1.0:
        rgb = rgb / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=-1)
    mn = rgb.min(axis=-1)
    delta = mx - mn
    safe = np.where(delta > 0, delta, 1.0)
    h = np.where(
        mx == r,
        ((g - b) / safe) % 6,
        np.where(mx == g, (b - r) / safe + 2, (r - g) / safe + 4),
    )
    h = np.where(delta > 0, 60.0 * h, 0.0)
    s = np.where(mx > 0, delta / np.where(mx > 0, mx, 1.0), 0.0)
    return np.stack([h, s, mx], axis=-1)


@dataclass
class ColorSpec:
    hue: float = 0.0  # degrees; 0 = red, 120 = green, 240 = blue
    hue_tol: float = 20.0
    sat_min: float = 0.5
    val_min: float = 0.25

    def mask(self, img: np.ndarray) -> np.ndarray:
        hsv = rgb_to_hsv(img)
        dh = np.abs((hsv[..., 0] - self.hue + 180.0) % 360.0 - 180.0)  # circular distance
        return (dh <= self.hue_tol) & (hsv[..., 1] >= self.sat_min) & (hsv[..., 2] >= self.val_min)


class KalmanCV2D:
    """Constant-velocity Kalman filter on image coordinates; state (u, v, du, dv)."""

    def __init__(self, dt: float, accel_std: float = 2000.0, meas_std: float = 1.0):
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        # white-noise acceleration model
        q = accel_std**2
        g = np.array([[dt**2 / 2], [dt]])
        Q1 = q * (g @ g.T)
        self.Q = np.zeros((4, 4))
        self.Q[np.ix_([0, 2], [0, 2])] = Q1
        self.Q[np.ix_([1, 3], [1, 3])] = Q1
        self.H = np.eye(2, 4)
        self.R = meas_std**2 * np.eye(2)
        self.x: np.ndarray | None = None
        self.P = np.diag([meas_std**2, meas_std**2, 1e6, 1e6])

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].copy()

    def update(self, z: np.ndarray) -> None:
        if self.x is None:
            self.x = np.array([z[0], z[1], 0.0, 0.0])
            return
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    @property
    def position_std(self) -> float:
        return float(np.sqrt(max(self.P[0, 0], self.P[1, 1])))


@dataclass
class Track:
    raw: np.ndarray  # (N, 2) centroid measurements, NaN where the marker wasn't found
    filtered: np.ndarray  # (N, 2) Kalman estimate (prediction when no measurement)
    area: np.ndarray  # (N,) number of marker pixels used

    @property
    def found(self) -> np.ndarray:
        return np.isfinite(self.raw[:, 0])


def track_marker(
    frames: np.ndarray,
    fps: float,
    color: ColorSpec | None = None,
    gate: float = 40.0,
    min_area: int = 3,
    accel_std: float = 2000.0,
) -> Track:
    """Track a single coloured marker through ``frames`` (N, H, W, 3)."""
    color = color or ColorSpec()
    n = len(frames)
    raw = np.full((n, 2), np.nan)
    filt = np.full((n, 2), np.nan)
    area = np.zeros(n, dtype=int)
    kf = KalmanCV2D(1.0 / fps, accel_std=accel_std)
    for i, img in enumerate(frames):
        pred = kf.predict() if kf.x is not None else None
        ys, xs = np.nonzero(color.mask(img))
        if xs.size and pred is not None:
            # widen the gate while uncertain (after dropouts)
            radius = gate + 3.0 * kf.position_std
            keep = (xs + 0.5 - pred[0]) ** 2 + (ys + 0.5 - pred[1]) ** 2 <= radius**2
            xs, ys = xs[keep], ys[keep]
        elif xs.size:
            # no prior: lock onto the densest cluster around the median red pixel
            cu, cv = np.median(xs), np.median(ys)
            keep = (xs - cu) ** 2 + (ys - cv) ** 2 <= gate**2
            xs, ys = xs[keep], ys[keep]
        if xs.size >= min_area:
            z = np.array([xs.mean() + 0.5, ys.mean() + 0.5])  # pixel centres at +0.5
            raw[i] = z
            area[i] = xs.size
            kf.update(z)
        if kf.x is not None:
            filt[i] = kf.x[:2]
    return Track(raw=raw, filtered=filt, area=area)


def read_video(path: str, max_frames: int | None = None) -> tuple[np.ndarray, float]:
    """Read a video file to RGB frames with OpenCV. Returns (frames, fps)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while max_frames is None or len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(bgr[..., ::-1])
    cap.release()
    return np.stack(frames), float(fps)


def write_video(frames: np.ndarray, path: str, fps: float) -> None:
    """Write RGB frames to an .mp4 with OpenCV (for round-trip tests and demos)."""
    import cv2

    h, w = frames.shape[1:3]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        out.write(np.ascontiguousarray(f[..., ::-1]))
    out.release()
