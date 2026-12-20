"""Tracking by background subtraction: small or plain objects without a marker.

The phone stands still on a tripod, so whatever differs from the empty scene is the
moving object, its shadow or sensor noise. Per frame:

1. Background: per-pixel median of frames sampled across the whole clip. The object
   covers any one pixel for much less than half the clip, so the median is the empty
   scene (no frame without the object is needed).
2. Noise: robust sigma (median absolute deviation) of frame minus background.
3. Foreground: pixels more than ``k`` sigmas away from the background in any channel.
4. Shadows out: a shadow makes the floor darker by some factor but keeps its colour, so
   a pixel darker than the background by a factor in ``shadow_ratio`` with the same
   chromaticity (r, g divided by r + g + b) is dropped.
5. Opening (erode, then dilate): removes thin things, like a pendulum string, and
   isolated noisy pixels.
6. Connected components (row runs joined with union-find).
7. The blob nearest the Kalman prediction, with an area not too far from the object's
   area at the start, is the object; its centroid, with edge pixels weighted by how
   much they differ, is the measurement.

Everything here is NumPy; OpenCV is only used to read the video.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tracking import KalmanCV2D, Track


def _sample(frames: np.ndarray, samples: int) -> np.ndarray:
    idx = np.unique(np.linspace(0, len(frames) - 1, min(samples, len(frames))).round().astype(int))
    return np.asarray(frames)[idx].astype(np.float32)


def _halves(stack: np.ndarray, k: float, min_diff: float):
    """Median, noise sigma, first- and second-half medians and where the halves disagree."""
    bg = np.median(stack, axis=0)
    sigma = max(1.4826 * float(np.median(np.abs(stack - bg))), 1.0)
    half = len(stack) // 2
    if half < 3:
        return bg, sigma, bg, bg, np.zeros(bg.shape[:2], bool)
    early, late = np.median(stack[:half], axis=0), np.median(stack[half:], axis=0)
    changed = np.abs(early - late).max(-1) > max(k * sigma, min_diff)
    return bg, sigma, early, late, changed


def _contrast(img: np.ndarray, region: np.ndarray) -> float:
    """How much a region differs from the ring of pixels around it (mean colour)."""
    ring = dilate(region, 3) & ~region
    if not ring.any():
        return 0.0
    return float(np.abs(img[region].mean(0) - img[ring].mean(0)).max())


def background_model(
    frames: np.ndarray,
    samples: int = 41,
    k: float = 5.0,
    min_diff: float = 12.0,
) -> tuple[np.ndarray, float]:
    """The empty scene and the noise sigma of a frame around it.

    Median of ``samples`` frames spread over the clip, except where something sat still
    for a long time. A clip starts with the object at rest and often ends with it at
    rest somewhere else; if it stops early, the median there is the object. So the first
    and second half get their own medians. Where they disagree, either the object sat
    there at the start (the second half is clean) or it stopped there (the first half is
    clean). Which one: the object stands out from the ring of floor around it, the floor
    doesn't, so a place that stands out more in the first frame than in the last held
    the object at the start. The sigma is robust (1.4826 x median absolute deviation over
    all sampled pixels), at least one grey level.
    """
    stack = _sample(frames, samples)
    bg, sigma, early, late, changed = _halves(stack, k, min_diff)
    if not changed.any():
        return bg, sigma
    first = np.asarray(frames[0], np.float32)
    last = np.asarray(frames[-1], np.float32)
    lab, n = label(dilate(changed, 2))  # fragments of one resting object count together
    out = bg.copy()
    for c in range(1, n + 1):
        region = lab == c
        at_start = _contrast(first, region) > _contrast(last, region)
        fill = region & dilate(changed, 1)
        out[fill] = (late if at_start else early)[fill]
    return out, sigma


def chromaticity(img: np.ndarray) -> np.ndarray:
    """(r, g) / (r + g + b): the colour of a pixel without its brightness."""
    img = np.asarray(img, np.float32)
    s = img.sum(-1, keepdims=True) + 1e-3
    return img[..., :2] / s


@dataclass
class Subtractor:
    """Foreground mask of a frame against a fixed background."""

    background: np.ndarray  # (H, W, 3) float
    sigma: float
    k: float = 5.0
    min_diff: float = 12.0  # grey levels: ignore differences smaller than this whatever sigma says
    shadows: bool = True
    shadow_ratio: tuple[float, float] = (0.3, 0.8)
    shadow_chroma: float = 0.03

    def __post_init__(self) -> None:
        self._bg_v = self.background.max(-1)
        self._bg_c = chromaticity(self.background)

    def classify(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(difference to the background, foreground mask, shadow mask)."""
        img = np.asarray(frame, np.float32)
        diff = np.abs(img - self.background).max(-1)
        fg = diff > max(self.k * self.sigma, self.min_diff)
        shadow = np.zeros_like(fg)
        if self.shadows:
            ratio = img.max(-1) / np.maximum(self._bg_v, 1.0)
            lo, hi = self.shadow_ratio
            same_colour = np.abs(chromaticity(img) - self._bg_c).max(-1) < self.shadow_chroma
            shadow = fg & (ratio >= lo) & (ratio <= hi) & same_colour
        return diff, fg & ~shadow, shadow

    def mask(self, frame: np.ndarray) -> np.ndarray:
        return self.classify(frame)[1]


def _shift_all(mask: np.ndarray, r: int, op) -> np.ndarray:
    """``op`` (np.logical_and / or) over all shifts within a (2r+1) square."""
    h, w = mask.shape
    pad = np.pad(mask, r, constant_values=False)
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out = op(out, pad[r + dy : r + dy + h, r + dx : r + dx + w])
    return out


def erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    return _shift_all(mask, r, np.logical_and) if r > 0 else mask


def dilate(mask: np.ndarray, r: int = 1) -> np.ndarray:
    return _shift_all(mask, r, np.logical_or) if r > 0 else mask


def opening(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """Erode then dilate: things thinner than 2r + 1 pixels disappear, blobs keep their shape."""
    return dilate(erode(mask, r), r)


def label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8-connected components. Returns (labels with 0 = background and 1..n, n).

    Works on runs of set pixels in each row (a sparse mask has few), joins runs that
    touch in consecutive rows with union-find, then paints the runs.
    """
    m = np.asarray(mask, bool)
    h, w = m.shape
    d = np.diff(np.pad(m.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(d == 1)
    _, ends = np.nonzero(d == -1)  # exclusive; same row-major order as the starts
    n = len(rows)
    labels = np.zeros((h, w), np.int32)
    if n == 0:
        return labels, 0
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = np.searchsorted(rows, np.arange(h + 1))  # runs of row y: first[y]:first[y+1]
    for y in range(1, h):
        i, i_end = first[y - 1], first[y]
        j, j_end = first[y], first[y + 1]
        while i < i_end and j < j_end:
            # 8-connected: runs touch if they overlap after widening one by a pixel
            if starts[i] <= ends[j] and starts[j] <= ends[i]:
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            if ends[i] < ends[j]:
                i += 1
            else:
                j += 1
    roots = np.array([find(a) for a in range(n)])
    _, comp = np.unique(roots, return_inverse=True)
    for r, s, e, c in zip(rows, starts, ends, comp):
        labels[r, s:e] = c + 1
    return labels, int(comp.max()) + 1


def inradius(mask: np.ndarray) -> int:
    """How many 3x3 erosions a mask survives (its thickest part's half width, in px)."""
    r, m = 0, np.asarray(mask, bool)
    while True:
        m = erode(m, 1)
        if not m.any():
            return r
        r += 1


def core(mask: np.ndarray) -> np.ndarray:
    """The thick part of one blob: opening with half the blob's own inradius removes
    whatever is much thinner than its thickest part (a string hanging off a pendulum
    bob, an arm holding the object), then the biggest piece left is kept."""
    r = max(1, inradius(mask) // 2)
    opened = opening(mask, r)
    lab, n = label(opened)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    return lab == 1 + int(np.argmax(sizes))


@dataclass
class Blob:
    centroid: np.ndarray  # (u, v) of the blob's thick core, pixel centres at +0.5
    area: int  # pixels of the whole blob
    core: tuple[np.ndarray, np.ndarray] | None = None  # (rows, cols) of the core pixels


def blobs(mask: np.ndarray, min_area: int = 4) -> list[Blob]:
    """Connected blobs of a mask with at least ``min_area`` pixels; each centroid is
    taken over the blob's :func:`core`."""
    lab, n = label(mask)
    out = []
    for i, (sy, sx) in enumerate(_bounding_boxes(lab, n)):
        piece = lab[sy, sx] == i + 1
        area = int(piece.sum())
        if area < min_area:
            continue
        ys, xs = np.nonzero(core(np.pad(piece, 2)))
        ys, xs = ys - 2 + sy.start, xs - 2 + sx.start
        out.append(Blob(np.array([xs.mean() + 0.5, ys.mean() + 0.5]), area, (ys, xs)))
    return out


def soft_centroid(blob: Blob, diff: np.ndarray, shadow: np.ndarray) -> np.ndarray:
    """Centroid of the blob's core and a one-pixel ring around it, each pixel weighted
    by how much it differs from the background (full weight from 2/3 of the object's
    typical difference). Edge pixels that the object only partly covers count partly, so
    the centre doesn't jump by a pixel row each time noise flips a pixel at the
    threshold; shadow pixels in the ring don't count."""
    region = np.zeros(diff.shape, bool)
    region[blob.core] = True
    region = dilate(region, 1) & ~shadow
    full = max(float(np.median(diff[blob.core])) * 2 / 3, 1e-6)
    w = np.clip(diff / full, 0.0, 1.0) * region
    ys, xs = np.nonzero(w)
    ww = w[ys, xs]
    return np.array([(ww * xs).sum() / ww.sum() + 0.5, (ww * ys).sum() / ww.sum() + 0.5])


def _bounding_boxes(lab: np.ndarray, n: int) -> list[tuple[slice, slice]]:
    ys, xs = np.nonzero(lab)
    ids = lab[ys, xs] - 1
    boxes = []
    for i in range(n):
        sel = ids == i
        y, x = ys[sel], xs[sel]
        boxes.append((slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1)))
    return boxes


def track_moving(
    frames: np.ndarray,
    fps: float,
    start: tuple[float, float] | None = None,
    *,
    k: float = 5.0,
    shadows: bool = True,
    open_radius: int = 1,
    min_area: int = 4,
    area_factor: float = 4.0,
    gate: float = 40.0,
    accel_std: float = 2000.0,
    samples: int = 41,
    keep_offset: bool = False,
) -> Track:
    """Track one object through ``frames`` by subtracting the empty scene.

    ``start`` (u, v in frame 0) picks the object when other things move too; without
    it the biggest blob of the first frame where anything differs is taken. A blob counts
    only if it is within ``gate`` pixels (plus the Kalman filter's uncertainty) of the
    prediction and its area is within ``area_factor`` of the object's area when first
    found, which keeps a hand, a shadow that survived or a passing person out. Frames
    without such a blob are NaN in ``raw``. ``area`` holds the blob's pixel count.

    With ``keep_offset`` the track follows ``start`` itself instead of the blob's
    centre: the offset between them in the first frame is kept (a sliding box whose
    tracked point is its top face, not the middle of what the camera sees). Only for
    objects that slide without turning.
    """
    bg, sigma = background_model(frames, samples, k=k)
    sub = Subtractor(bg, sigma, k=k, shadows=shadows)
    n = len(frames)
    raw = np.full((n, 2), np.nan)
    filt = np.full((n, 2), np.nan)
    area = np.zeros(n, dtype=int)
    kf = KalmanCV2D(1.0 / fps, accel_std=accel_std)
    ref_area: float | None = None
    offset = np.zeros(2)
    for i, img in enumerate(frames):
        pred = kf.predict() if kf.x is not None else None
        diff, fg, shadow = sub.classify(img)
        found = blobs(opening(fg, open_radius), min_area)
        pick: Blob | None = None
        if found and pred is None:
            if start is not None:
                near = [b for b in found if np.linalg.norm(b.centroid - start) <= gate]
                pick = min(near, key=lambda b: np.linalg.norm(b.centroid - start)) if near else None
            else:
                pick = max(found, key=lambda b: b.area)
        elif found:
            radius = gate + 3.0 * kf.position_std
            ok = [
                b
                for b in found
                if np.linalg.norm(b.centroid - pred) <= radius
                and ref_area / area_factor <= b.area <= ref_area * area_factor
            ]
            pick = min(ok, key=lambda b: np.linalg.norm(b.centroid - pred)) if ok else None
        if pick is not None:
            centre = soft_centroid(pick, diff, shadow)
            if ref_area is None:
                ref_area = float(pick.area)
                if keep_offset and start is not None:
                    offset = np.asarray(start, float) - centre
            z = centre + offset
            raw[i] = z
            area[i] = pick.area
            kf.update(z)
        if kf.x is not None:
            filt[i] = kf.x[:2]
    return Track(raw=raw, filtered=filt, area=area)
