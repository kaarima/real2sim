"""On-disk format for recorded clips (see docs/capture_guide.md)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .scenes import get_scene
from .tracking import ColorSpec


@dataclass
class ClipMeta:
    scene: str
    fps: float
    known: dict[str, float] = field(default_factory=dict)
    free: list[str] = field(default_factory=list)
    marker: dict[str, float] = field(default_factory=dict)
    start_frame: int | None = 0  # None: find the release automatically (clip starts at rest)
    end_frame: int | None = None
    scale_m_per_px: float | None = None
    notes: str = ""

    def validate(self) -> None:
        scene = get_scene(self.scene)  # raises on unknown scene
        names = {s.name for s in scene.params}
        unknown = (set(self.known) | set(self.free)) - names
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
        """RGB frames of the free motion (start_frame..end_frame) and the clip's fps.
        With ``start_frame`` None the frames start at 0 (the release is found later)."""
        from .tracking import read_video

        frames, _ = read_video(self.video, max_frames=self.meta.end_frame)
        return frames[self.meta.start_frame or 0 :], self.meta.fps

    def view_path(self) -> Path | None:
        """``view.json`` of this clip, else of its session folder (shared by all clips)."""
        for folder in (self.path, self.path.parent):
            if (folder / "view.json").exists():
                return folder / "view.json"
        return None


def find_clips(root: str | Path) -> list[Clip]:
    """All clip folders (containing clip.json) below ``root``, sorted by path."""
    return [Clip.open(p.parent) for p in sorted(Path(root).rglob("clip.json"))]
