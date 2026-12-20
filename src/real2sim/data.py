"""On-disk format for recorded clips (see docs/capture_guide.md)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .scenes import get_scene
from .tracking import ColorSpec


TRACKERS = ("marker", "appearance", "background")


@dataclass
class ClipMeta:
    scene: str
    fps: float
    known: dict[str, float] = field(default_factory=dict)
    free: list[str] = field(default_factory=list)
    marker: dict[str, float] = field(default_factory=dict)
    start_frame: int | None = None  # last frame before the release; None: detect it
    end_frame: int | None = None
    scale_m_per_px: float | None = None
    object: str | None = None  # clips of the same object are fitted together (run_session(joint=True))
    point: list[float] | None = None  # (u, v) of the point to track in frame 0: no marker, learned tracker
    patch: int = 48  # learned tracker's patch side, px (the object should fill a good part of it)
    tracker: str | None = None  # "marker", "appearance" or "background"; None: appearance if point, else marker
    notes: str = ""

    def validate(self) -> None:
        scene = get_scene(self.scene)  # raises on unknown scene
        names = {s.name for s in scene.params}
        unknown = (set(self.known) | set(self.free)) - names - {"time_offset"}
        if unknown:
            raise ValueError(f"{self.scene} has no parameters {sorted(unknown)}; available: {sorted(names)}")
        both = set(self.known) & set(self.free)
        if both:
            raise ValueError(f"parameters both known and free: {sorted(both)}")
        if not self.free:
            raise ValueError("nothing to identify: 'free' is empty")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.end_frame is not None and self.end_frame <= (self.start_frame or 0):
            raise ValueError("end_frame must be after start_frame")
        ColorSpec(**self.marker)  # raises on unknown keys
        if self.point is not None and len(self.point) != 2:
            raise ValueError("point must be [u, v] (pixels in the first frame)")
        if self.tracker not in (None, *TRACKERS):
            raise ValueError(f"tracker must be one of {TRACKERS}, got {self.tracker!r}")
        if self.tracker == "appearance" and self.point is None:
            raise ValueError('tracker "appearance" needs "point": the pixel to follow in frame 0')

    @property
    def tracker_name(self) -> str:
        """The tracker to use: as given, else appearance with a point and marker without."""
        if self.tracker is not None:
            return self.tracker
        return "appearance" if self.point is not None else "marker"

    @property
    def color(self) -> ColorSpec:
        return ColorSpec(**self.marker)

    @classmethod
    def load(cls, path: str | Path) -> "ClipMeta":
        raw = json.loads(Path(path).read_text())
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
        meta = cls(**raw)
        meta.validate()
        return meta

    def save(self, path: str | Path) -> None:
        self.validate()
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")


@dataclass
class Clip:
    path: Path
    meta: ClipMeta

    @property
    def video(self) -> Path:
        return self.path / "video.mp4"

    @classmethod
    def open(cls, folder: str | Path) -> "Clip":
        folder = Path(folder)
        return cls(path=folder, meta=ClipMeta.load(folder / "clip.json"))

    def frames(self):
        """RGB frames from ``start_frame`` (or the first frame when it is not set) to
        ``end_frame``, and the clip's fps."""
        from .tracking import read_video

        frames, _ = read_video(self.video, max_frames=self.meta.end_frame)
        return frames[self.meta.start_frame or 0 :], self.meta.fps


def find_clips(root: str | Path) -> list[Clip]:
    """All clip folders (containing clip.json) below ``root``, sorted by path."""
    return [Clip.open(p.parent) for p in sorted(Path(root).rglob("clip.json"))]
