"""A learned tracker for objects without a coloured marker (MOSSE correlation filter).

The colour tracker needs a piece of red tape. Here the tracker *learns what the object
looks like* from the first frame instead: a correlation filter ``H`` is trained so that
correlating it with a patch around the object gives a sharp peak exactly at the point
to track. Training is a ridge regression that has a closed form in the Fourier domain
(Bolme et al., "Visual Object Tracking using Adaptive Correlation Filters", CVPR 2010):

    H* = sum_i G . conj(F_i) / (sum_i F_i . conj(F_i) + eps)

where ``F_i`` are FFTs of training patches (the first patch, slightly rotated, scaled
and shifted so the filter tolerates small changes) and ``G`` is the FFT of the desired
response, a narrow Gaussian at the patch centre. Each new frame:

1. cut a patch around the Kalman-predicted position (bilinear, sub-pixel);
2. correlate (one FFT, one product, one inverse FFT) and take the peak, refined to
   sub-pixel with a parabola through its neighbours;
3. judge the peak with the peak-to-sidelobe ratio (PSR): a low PSR means the object is
   occluded or lost, and the frame is reported as NaN, like the colour tracker does;
4. update the filter with a running average (learning rate ``rate``), so slow changes
   in lighting, shading or angle are learned as the object moves.

Everything is NumPy (``numpy.fft``); the output is the same :class:`~real2sim.tracking.Track`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tracking import KalmanCV2D, Track


def to_gray(img: np.ndarray) -> np.ndarray:
    """uint8 RGB (H, W, 3) or gray (H, W) -> float gray in [0, 255]."""
    img = np.asarray(img, float)
    if img.ndim == 3:
        img = img @ np.array([0.299, 0.587, 0.114])
    return img


def sample_patch(gray: np.ndarray, center: tuple[float, float], size: int, angle: float = 0.0, scale: float = 1.0) -> np.ndarray:
    """``size`` x ``size`` patch centred on ``center`` (u, v; pixel centres at +0.5),
    bilinear, optionally rotated by ``angle`` (rad) and zoomed by ``scale``. Outside the
    image the border pixel is repeated."""
    h, w = gray.shape
    r = (np.arange(size) - (size - 1) / 2.0) / scale
    dx, dy = np.meshgrid(r, r)
    c, s = np.cos(angle), np.sin(angle)
    x = center[0] - 0.5 + c * dx - s * dy  # to array coordinates (centres at integers)
    y = center[1] - 0.5 + s * dx + c * dy
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.clip(np.floor(x).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    fx, fy = x - x0, y - y0
    a = gray[y0, x0] * (1 - fx) + gray[y0, x0 + 1] * fx
    b = gray[y0 + 1, x0] * (1 - fx) + gray[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def preprocess(patch: np.ndarray, window: np.ndarray) -> np.ndarray:
    """log, zero mean, unit norm, cosine window: makes the filter care about structure,
    not brightness, and hides the patch border (the FFT treats patches as periodic)."""
    p = np.log1p(patch)
    p = (p - p.mean()) / (p.std() + 1e-5)
    return p * window


def gaussian_peak(size: int, sigma: float, offset: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """The desired response: a Gaussian at the patch centre moved by ``offset`` (u, v)."""
    r = np.arange(size) - (size - 1) / 2.0
    dx, dy = np.meshgrid(r - offset[0], r - offset[1])
    return np.exp(-(dx**2 + dy**2) / (2 * sigma**2))


def psr(response: np.ndarray, peak: tuple[int, int], exclude: int = 5) -> float:
    """Peak-to-sidelobe ratio: (peak - mean) / std of the response outside a
    ``(2 exclude + 1)``-pixel square around the peak. ~20+ on a clean track, < ~7 lost."""
    i, j = peak
    mask = np.ones_like(response, bool)
    mask[max(0, i - exclude) : i + exclude + 1, max(0, j - exclude) : j + exclude + 1] = False
    side = response[mask]
    return float((response[i, j] - side.mean()) / (side.std() + 1e-12))


def _subpixel(values: np.ndarray) -> float:
    """Offset of the vertex of a parabola through three values (left, centre, right)."""
    left, mid, right = values
    den = left - 2 * mid + right
    return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (left - right) / den, -0.5, 0.5))


@dataclass
class MosseFilter:
    """The learned appearance model: numerator ``A`` and denominator ``B`` (Fourier)."""

    size: int
    A: np.ndarray
    B: np.ndarray
    G: np.ndarray
    window: np.ndarray
    eps: float = 1e-2

    @classmethod
    def train(
        cls,
        gray: np.ndarray,
        center: tuple[float, float],
        size: int = 48,
        sigma: float = 2.0,
        n_aug: int = 8,
        rng: np.random.Generator | int | None = 0,
    ) -> "MosseFilter":
        """Learn the filter from one frame: the patch at ``center`` plus ``n_aug``
        slightly rotated (±10°), zoomed (±5 %) and shifted (±1 px) copies, each with the
        desired peak moved along with the point to track."""
        rng = np.random.default_rng(rng)
        window = np.outer(np.hanning(size), np.hanning(size))
        G = np.fft.fft2(gaussian_peak(size, sigma))
        A = np.zeros((size, size), complex)
        B = np.zeros((size, size), complex)
        for k in range(n_aug + 1):
            if k == 0:
                angle, scale, shift = 0.0, 1.0, np.zeros(2)
            else:
                angle = rng.uniform(-0.17, 0.17)
                scale = rng.uniform(0.95, 1.05)
                shift = rng.uniform(-1.0, 1.0, 2)
            # sample around a shifted centre: the object point sits at -shift in the patch
            F = np.fft.fft2(preprocess(sample_patch(gray, (center[0] + shift[0], center[1] + shift[1]), size, angle, scale), window))
            Gk = np.fft.fft2(gaussian_peak(size, sigma, (-shift[0] * scale, -shift[1] * scale)))
            A += Gk * np.conj(F)
            B += F * np.conj(F)
        return cls(size=size, A=A, B=B, G=G, window=window)

    def respond(self, gray: np.ndarray, center: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        """Correlation response of the patch at ``center`` and the patch's FFT."""
        F = np.fft.fft2(preprocess(sample_patch(gray, center, self.size), self.window))
        H = self.A / (self.B + self.eps * self.B.real.mean())
        return np.real(np.fft.ifft2(F * H)), F

    def locate(self, gray: np.ndarray, center: tuple[float, float]) -> tuple[np.ndarray, float, np.ndarray]:
        """Where the object is near ``center``: (u, v), the PSR, and the patch FFT."""
        resp, F = self.respond(gray, center)
        i, j = np.unravel_index(np.argmax(resp), resp.shape)
        di = _subpixel(resp[[i - 1, i, (i + 1) % self.size], j]) if 0 < i else 0.0
        dj = _subpixel(resp[i, [j - 1, j, (j + 1) % self.size]]) if 0 < j else 0.0
        c = (self.size - 1) / 2.0
        uv = np.array([center[0] + j + dj - c, center[1] + i + di - c])
        return uv, psr(resp, (i, j)), F

    def search(self, gray: np.ndarray, center: tuple[float, float], rings: int = 2) -> tuple[np.ndarray, float]:
        """Look around ``center`` on a grid of patches half a patch apart (``rings`` deep)
        and keep the sharpest peak: re-finds the object after a jump or an occlusion."""
        step = self.size / 2.0
        best = (np.asarray(center, float), -np.inf)
        for dy in range(-rings, rings + 1):
            for dx in range(-rings, rings + 1):
                uv, quality, _ = self.locate(gray, (center[0] + dx * step, center[1] + dy * step))
                if quality > best[1]:
                    best = (uv, quality)
        return best

    def update(self, gray: np.ndarray, center: tuple[float, float], rate: float) -> None:
        """Running-average the filter toward the patch at ``center``."""
        F = np.fft.fft2(preprocess(sample_patch(gray, center, self.size), self.window))
        self.A = rate * self.G * np.conj(F) + (1 - rate) * self.A
        self.B = rate * F * np.conj(F) + (1 - rate) * self.B


def track_object(
    frames: np.ndarray,
    fps: float,
    start: tuple[float, float],
    size: int = 48,
    rate: float = 0.1,
    min_psr: float = 7.0,
    rel_psr: float = 0.3,
    search: int = 2,
    accel_std: float = 2000.0,
) -> Track:
    """Track the point ``start`` (u, v in frame 0, pixel centres at +0.5) through
    ``frames`` by its appearance. ``size`` is the patch side in pixels: the object should
    fill a good part of it, and it bounds how far the object can move between frames
    beyond what the Kalman filter predicts; when the peak there is weak, patches up to
    ``search`` half-patches away are tried too. ``area`` holds the PSR (x100) instead of a
    pixel count.

    A peak counts only if its PSR is at least ``min_psr`` and at least ``rel_psr`` times
    the median PSR of the last ten found frames: a well-textured object scores 50+, and
    a patch of background that happens to look a bit like it (during an occlusion)
    scores far less, so it is reported as lost instead of learned.
    """
    n = len(frames)
    raw = np.full((n, 2), np.nan)
    filt = np.full((n, 2), np.nan)
    area = np.zeros(n, dtype=int)
    gray0 = to_gray(frames[0])
    model = MosseFilter.train(gray0, start, size)
    kf = KalmanCV2D(1.0 / fps, accel_std=accel_std)
    kf.update(np.asarray(start, float))
    raw[0] = filt[0] = start
    area[0] = 0
    recent: list[float] = []
    for i in range(1, n):
        gray = to_gray(frames[i])
        pred = kf.predict()
        need = max(min_psr, rel_psr * float(np.median(recent[-10:]))) if recent else min_psr
        uv, quality, _ = model.locate(gray, tuple(pred))
        if quality < need:  # not where the motion model expected it: look around
            uv, quality = model.search(gray, tuple(pred), rings=search)
        if quality >= need:
            uv, quality, _ = model.locate(gray, tuple(uv))  # re-centre: the peak is sharpest mid-patch
            recent.append(quality)
            raw[i] = uv
            area[i] = int(round(100 * quality))
            kf.update(uv)
            model.update(gray, tuple(uv), rate)
        filt[i] = kf.x[:2]
    return Track(raw=raw, filtered=filt, area=area)
