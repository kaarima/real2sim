"""On-disk format for recorded clips (see docs/capture_guide.md)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .scenes import Scene, TwoLinkArm, get_scene
from .tracking import ColorSpec


TRACKERS = ("marker", "appearance", "background")
VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp")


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
    downscale: int | None = None  # shrink frames by this factor while reading; None: only if the clip won't fit in memory
    target: str | None = None  # the scene's site the tracker follows ("center" for a plain can); None: the marker
    command: str | None = None  # an arm take: the joint targets it was sent, a CSV in the clip folder (read_command)
    notes: str = ""

    def validate(self) -> None:
        scene = get_scene(self.scene)  # raises on unknown scene
        scene.site(self.target)  # raises on a site the scene can't track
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
        if self.downscale is not None and (not isinstance(self.downscale, int) or self.downscale < 1):
            raise ValueError("downscale must be a whole number >= 1")
        if self.tracker == "appearance" and self.point is None:
            raise ValueError('tracker "appearance" needs "point": the pixel to follow in frame 0')
        if self.command is not None:
            if not isinstance(scene, TwoLinkArm):
                raise ValueError(f'"command" is for arm takes (two_link_arm), not {self.scene}')
            if Path(self.command).name != self.command:
                raise ValueError('"command" is a file name in the clip folder, e.g. "command.csv"')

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
        """Read and check a clip.json. Every problem comes back as a ValueError that
        starts with the file's path, so a typo in one clip of a session is easy to find."""
        try:
            raw = json.loads(Path(path).read_text())
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: not valid JSON, line {e.lineno} column {e.colno}: {e.msg}") from None
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: should hold one JSON object {{...}}, got {type(raw).__name__}")
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        missing = {"scene", "fps"} - set(raw)
        if missing:
            raise ValueError(f"{path}: missing {sorted(missing)}")
        meta = cls(**raw)
        try:
            meta.validate()
        except (ValueError, KeyError, TypeError) as e:
            msg = e.args[0] if isinstance(e, KeyError) and e.args else e
            raise ValueError(f"{path}: {msg}") from None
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

    def scene(self) -> Scene:
        """The scene to fit: the arm following the take's own ``command`` file when
        clip.json names one, else the scene as it is."""
        if self.meta.command is None:
            return get_scene(self.meta.scene)
        return TwoLinkArm.with_command(*read_command(self.path / self.meta.command))

    def require_video(self) -> Path:
        """``video.mp4``, or a FileNotFoundError that says what is in the folder instead
        (a phone names its files IMG_1234.MOV or VID_20270115.mp4)."""
        if self.video.is_file():
            return self.video
        others = sorted(p.name for p in self.path.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
        hint = (
            f"; found {', '.join(others)}: rename it to video.mp4 (convert a .mov with "
            "ffmpeg -i in.mov -c copy video.mp4)"
            if others
            else "; copy the take there as video.mp4"
        )
        raise FileNotFoundError(f"{self.path}: no video.mp4{hint}")

    def read_factor(self) -> int:
        """How much the frames are shrunk while reading: ``downscale`` from clip.json,
        else the smallest factor that fits the clip in memory (1 for short clips)."""
        from .tracking import choose_factor, video_info

        self.require_video()
        if self.meta.downscale is not None:
            return self.meta.downscale
        n, w, h, _ = video_info(self.video)
        if self.meta.end_frame is not None:
            n = min(n, self.meta.end_frame)
        return choose_factor(n, w, h)

    def size(self) -> tuple[int, int]:
        """(width, height) of the video file, full size."""
        from .tracking import video_info

        return video_info(self.require_video())[1:3]

    def frames(self):
        """RGB frames from ``start_frame`` (or the first frame when it is not set) to
        ``end_frame``, the clip's fps and the factor they were shrunk by."""
        from .tracking import read_video

        factor = self.read_factor()
        frames, _ = read_video(self.video, max_frames=self.meta.end_frame, factor=factor)
        return frames[self.meta.start_frame or 0 :], self.meta.fps, factor


COMMAND_COLUMNS = {("t", "q1", "q2"): 1.0, ("t", "q1_deg", "q2_deg"): np.pi / 180}


def read_command(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """An arm take's command log: a CSV whose header is ``t,q1,q2`` (seconds, radians) or
    ``t,q1_deg,q2_deg`` (degrees, as many arm tools log them), one row per command sent.
    Returns (times, n x 2 targets in radians). Time 0 can be anything (a clock reading):
    the first row is taken as the moment the arm was sent moving."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no command file; clip.json's \"command\" names it")
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        raise ValueError(f"{path}: empty")
    header = tuple(c.strip().lower() for c in lines[0].split(","))
    if header not in COMMAND_COLUMNS:
        want = " or ".join(",".join(h) for h in COMMAND_COLUMNS)
        raise ValueError(f"{path}: the first line should be {want}, got {lines[0]!r}")
    try:
        rows = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:]], float)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError(f"{path}: every row needs 3 values (t, q1, q2)")
    return rows[:, 0], rows[:, 1:] * COMMAND_COLUMNS[header]


def find_clips(root: str | Path) -> list[Clip]:
    """All clip folders (containing clip.json) below ``root``, sorted by path."""
    return [Clip.open(p.parent) for p in sorted(Path(root).rglob("clip.json"))]
