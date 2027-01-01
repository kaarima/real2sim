"""Parameterized MuJoCo scenes with known physical parameters.

Every scene exposes the same interface:

* ``scene.params``: the list of :class:`ParamSpec` (name, default, bounds, scale)
* ``scene.xml(params, cameras=...)``: the MJCF model for a given parameter dict
* ``scene.rollout(params, duration, fps)``: simulate and return a :class:`Trajectory`
  sampled at video frame times.

The tracked body of each scene carries a bright red ``marker`` material so that a
simple colour tracker (M3) can follow it in rendered or real videos.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

import mujoco
import numpy as np

TIMESTEP = 1.0 / 600.0  # divides 30/60/120 fps exactly
MARKER_RGBA = "0.9 0.1 0.1 1"


def incline_quat(incline_deg: float) -> np.ndarray:
    """Rotation about world y that tilts the floor by ``incline_deg``.

    Positive angles turn the floor's normal towards +x, so the surface runs downhill
    along +x (the direction the sliding and rolling scenes are launched in)."""
    half = math.radians(incline_deg) / 2.0
    return np.array([math.cos(half), 0.0, math.sin(half), 0.0])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product ``a * b`` of two (w, x, y, z) quaternions (rotate by b, then a)."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _fmt(v: Iterable[float]) -> str:
    return " ".join(f"{x:.10g}" for x in v)

_ASSETS = """
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.80" rgb2="0.62 0.62 0.60"
             width="512" height="512"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.80 0.86 0.92" rgb2="0.45 0.55 0.68"
             width="256" height="256"/>
    <material name="floor" texture="grid" texrepeat="10 10" reflectance="0"/>
    <material name="marker" rgba="{marker}"/>
    <material name="body" rgba="0.25 0.35 0.55 1"/>
  </asset>
""".format(marker=MARKER_RGBA)

# Physics-only rollouts skip textures: generating them dominates model compile time.
_ASSETS_PLAIN = """
  <asset>
    <material name="floor" rgba="0.7 0.7 0.7 1"/>
    <material name="marker" rgba="{marker}"/>
    <material name="body" rgba="0.25 0.35 0.55 1"/>
  </asset>
""".format(marker=MARKER_RGBA)

_VISUAL = """
  <visual>
    <global offwidth="1280" offheight="960"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.35 0.35 0.35" specular="0 0 0"/>
    <quality shadowsize="2048"/>
  </visual>
"""


@dataclass(frozen=True)
class ParamSpec:
    name: str
    default: float
    low: float
    high: float
    log: bool = False  # optimise in log space (positive, scale-free quantities)
    unit: str = ""

    def to_unit(self, value: float) -> float:
        """Map a physical value to [0, 1] (log-uniform if ``log``)."""
        if self.log:
            return (math.log(value) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))
        return (value - self.low) / (self.high - self.low)

    def from_unit(self, u: float) -> float:
        u = min(max(u, 0.0), 1.0)
        if self.log:
            return math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low)))
        return self.low + u * (self.high - self.low)


@dataclass
class Trajectory:
    """Motion sampled at video frame times."""

    t: np.ndarray  # (N,) seconds
    pos: np.ndarray  # (N, 3) world position of the tracked point
    qpos: np.ndarray  # (N, nq) full state, used for rendering
    scene: str = ""
    params: dict = field(default_factory=dict)

    @property
    def fps(self) -> float:
        return 1.0 / float(np.median(np.diff(self.t))) if len(self.t) > 1 else float("nan")


@dataclass(frozen=True)
class CameraSpec:
    """A pinhole camera placed by position + look-at target (MuJoCo convention)."""

    name: str = "cam"
    pos: tuple[float, float, float] = (0.6, -2.0, 0.6)
    lookat: tuple[float, float, float] = (0.6, 0.0, 0.1)
    fovy: float = 45.0  # vertical field of view, degrees

    def rotation(self) -> np.ndarray:
        """World-from-camera rotation; columns are camera x (right), y (up), z (backwards)."""
        pos, target = np.asarray(self.pos, float), np.asarray(self.lookat, float)
        back = pos - target
        back /= np.linalg.norm(back)
        up_world = np.array([0.0, 0.0, 1.0])
        if abs(back @ up_world) > 0.999:  # looking straight down/up
            up_world = np.array([0.0, 1.0, 0.0])
        right = np.cross(up_world, back)
        right /= np.linalg.norm(right)
        up = np.cross(back, right)
        return np.stack([right, up, back], axis=1)

    def mjcf(self) -> str:
        R = self.rotation()
        xy = " ".join(f"{v:.9g}" for v in np.concatenate([R[:, 0], R[:, 1]]))
        p = " ".join(f"{v:.9g}" for v in self.pos)
        return f'<camera name="{self.name}" pos="{p}" xyaxes="{xy}" fovy="{self.fovy}"/>'


class Scene:
    """Base class. Subclasses define ``name``, ``params``, ``_body`` and ``tracked``."""

    name: str = "scene"
    params: tuple[ParamSpec, ...] = ()
    tracked: str = ""  # name of the site whose world position is tracked by default
    # Every site a clip may track instead (``"target"`` in clip.json); the first is ``tracked``.
    targets: tuple[str, ...] = ("marker",)
    # Parameters that describe how one clip starts (push speed, drop height, release
    # angle) rather than the object itself: they change from clip to clip, the rest is
    # the physics a calibration should carry over.
    start: tuple[str, ...] = ()
    # Sizes measured with a ruler (an arm's link lengths): given in clip.json, not physics.
    geometry: tuple[str, ...] = ()
    default_duration: float = 2.0
    default_camera: CameraSpec = CameraSpec()
    timestep: float = TIMESTEP

    # -- parameters -----------------------------------------------------------------
    def defaults(self) -> dict[str, float]:
        return {s.name: s.default for s in self.params}

    def physics(self) -> list[str]:
        """Names of the parameters that describe the object (everything but ``start`` and
        ``geometry``)."""
        return [s.name for s in self.params if s.name not in self.start and s.name not in self.geometry]

    def site(self, target: str | None = None) -> str:
        """The site to track: ``target`` if given (checked against ``targets``), else ``tracked``."""
        if target is None:
            return self.tracked
        if target not in self.targets:
            raise ValueError(f"{self.name} can track {list(self.targets)}, not {target!r}")
        return target

    def spec(self, name: str) -> ParamSpec:
        for s in self.params:
            if s.name == name:
                return s
        raise KeyError(f"{self.name} has no parameter {name!r}")

    def resolve(self, params: Mapping[str, float] | None) -> dict[str, float]:
        p = self.defaults()
        for k, v in (params or {}).items():
            self.spec(k)  # raise on typos
            p[k] = float(v)
        return p

    # -- model ----------------------------------------------------------------------
    def _body(self, p: Mapping[str, float]) -> str:
        raise NotImplementedError

    def _extra(self, p: Mapping[str, float]) -> str:
        return ""

    def _init(self, model: mujoco.MjModel, data: mujoco.MjData, p: Mapping[str, float]) -> None:
        pass

    def _step(self, model: mujoco.MjModel, data: mujoco.MjData, p: Mapping[str, float]) -> None:
        """Advance by one ``timestep``. Scenes override this to sub-step around contacts."""
        self._control(model, data, p)
        mujoco.mj_step(model, data)

    def _control(self, model: mujoco.MjModel, data: mujoco.MjData, p: Mapping[str, float]) -> None:
        pass

    # -- inclined floor (scenes with an ``incline`` parameter, in degrees) -------------
    def incline(self, p: Mapping[str, float]) -> float:
        """Floor angle in radians (0 for scenes without an ``incline`` parameter)."""
        return math.radians(p.get("incline", 0.0))

    def downhill(self, p: Mapping[str, float]) -> np.ndarray:
        """Unit vector along the floor in the launch direction (+x when flat)."""
        a = self.incline(p)
        return np.array([math.cos(a), 0.0, -math.sin(a)])

    def floor_normal(self, p: Mapping[str, float]) -> np.ndarray:
        a = self.incline(p)
        return np.array([math.sin(a), 0.0, math.cos(a)])

    def on_floor(self, p: Mapping[str, float], height: float, quat=(1.0, 0.0, 0.0, 0.0)) -> str:
        """``pos`` and ``quat`` attributes of a body resting at the origin of the floor
        with its centre ``height`` above the surface; ``quat`` is its pose on a flat floor."""
        q = quat_mul(incline_quat(p.get("incline", 0.0)), np.asarray(quat, float))
        return f'pos="{_fmt(height * self.floor_normal(p))}" quat="{_fmt(q)}"'

    def floor_friction(self, p: Mapping[str, float]) -> str:
        # MuJoCo combines friction by taking the max over the two geoms, so the floor is
        # kept almost frictionless and each object carries its own coefficients.
        return "1e-4 1e-6 1e-6"

    def xml(
        self, params: Mapping[str, float] | None = None, cameras: Iterable[CameraSpec] = (), visual: bool = True
    ) -> str:
        """MJCF for ``params``. ``visual=False`` drops textures/lighting (same physics, faster compile)."""
        p = self.resolve(params)
        cams = "\n    ".join(c.mjcf() for c in cameras)
        floor_quat = f' quat="{_fmt(incline_quat(p["incline"]))}"' if p.get("incline", 0.0) else ""
        return f"""
<mujoco model="{self.name}">
  <option timestep="{self.timestep:.12g}"/>
  {_VISUAL if visual else ""}
  {_ASSETS if visual else _ASSETS_PLAIN}
  <worldbody>
    <light pos="0.5 -1.0 3" dir="0 0.3 -1" diffuse="0.55 0.55 0.55" castshadow="true"/>
    <geom name="floor" type="plane" size="10 10 0.1" material="floor" friction="{self.floor_friction(p)}"{floor_quat}/>
    {cams}
    {self._body(p)}
  </worldbody>
  {self._extra(p)}
</mujoco>
"""

    def build(
        self, params: Mapping[str, float] | None = None, cameras: Iterable[CameraSpec] = (), visual: bool = False
    ):
        p = self.resolve(params)
        model = mujoco.MjModel.from_xml_string(self.xml(p, cameras, visual=visual))
        data = mujoco.MjData(model)
        self._init(model, data, p)
        mujoco.mj_forward(model, data)
        return model, data, p

    # -- simulation -----------------------------------------------------------------
    def rollout(
        self,
        params: Mapping[str, float] | None = None,
        duration: float | None = None,
        fps: float = 60.0,
        on_frame: Callable[[mujoco.MjModel, mujoco.MjData], None] | None = None,
        target: str | None = None,
    ) -> Trajectory:
        """Simulate and sample the tracked point (``target``, default ``tracked``) at
        ``fps``. Frame 0 is the initial state."""
        duration = self.default_duration if duration is None else duration
        model, data, p = self.build(params)
        site = model.site(self.site(target)).id
        n = int(round(duration * fps)) + 1
        t = np.empty(n)
        pos = np.empty((n, 3))
        qpos = np.empty((n, model.nq))
        ratio = 1.0 / (fps * self.timestep)
        substeps = round(ratio)
        if substeps >= 1 and abs(ratio - substeps) < 1e-6:
            for i in range(n):
                if i > 0:
                    for _ in range(substeps):
                        self._step(model, data, p)
                    # mj_step leaves site_xpos at the pre-integration state: refresh it
                    mujoco.mj_kinematics(model, data)
                t[i] = data.time
                pos[i] = data.site_xpos[site]
                qpos[i] = data.qpos
                if on_frame is not None:
                    on_frame(model, data)
        else:
            # the frame spacing is not a whole number of steps (240 fps against 1/600 s
            # steps, 29.97 fps): step past each frame time and interpolate the tracked
            # point between the two steps around it; the state is the step just before
            mujoco.mj_kinematics(model, data)
            t0, p0, q0 = data.time, data.site_xpos[site].copy(), data.qpos.copy()
            for i in range(n):
                ti = i / fps
                while data.time < ti - 1e-12:
                    t0, p0, q0 = data.time, data.site_xpos[site].copy(), data.qpos.copy()
                    self._step(model, data, p)
                    mujoco.mj_kinematics(model, data)
                if data.time - t0 > 0 and ti < data.time:
                    a = (ti - t0) / (data.time - t0)
                    pos[i] = (1 - a) * p0 + a * data.site_xpos[site]
                    qpos[i] = q0 if a < 0.5 else data.qpos
                else:
                    pos[i] = data.site_xpos[site]
                    qpos[i] = data.qpos
                t[i] = ti
                if on_frame is not None:
                    on_frame(model, data)
        return Trajectory(t=t, pos=pos, qpos=qpos, scene=self.name, params=dict(p))


# ---------------------------------------------------------------------------------------
class SlidingBlock(Scene):
    """A box pushed along x that slides to rest under Coulomb friction.

    ``incline`` (degrees, known from the capture, not fitted) tilts the floor so it runs
    downhill along the push (negative: uphill)."""

    name = "sliding_block"
    tracked = "marker"
    start = ("initial_velocity", "incline")
    default_duration = 1.5
    params = (
        ParamSpec("mass", 1.0, 0.1, 10.0, log=True, unit="kg"),
        ParamSpec("friction", 0.3, 0.05, 1.0, log=True),
        ParamSpec("initial_velocity", 2.0, 0.5, 4.0, unit="m/s"),
        ParamSpec("incline", 0.0, -20.0, 20.0, unit="deg"),
    )
    default_camera = CameraSpec(pos=(0.35, -1.0, 0.4), lookat=(0.35, 0.0, 0.05))

    def _body(self, p):
        return f"""
    <body name="block" {self.on_floor(p, 0.05)}>
      <freejoint/>
      <geom name="block" type="box" size="0.05 0.05 0.05" mass="{p['mass']}" material="body"
            friction="{p['friction']} 0.005 0.0001"/>
      <!-- marker ball sits on the top face so it is never half hidden by the block -->
      <geom name="marker_geom" type="sphere" size="0.02" pos="0 0 0.07" material="marker"
            contype="0" conaffinity="0" mass="0"/>
      <site name="marker" pos="0 0 0.07" size="0.005"/>
    </body>"""

    def _init(self, model, data, p):
        data.qvel[0:3] = p["initial_velocity"] * self.downhill(p)


class BouncingBall(Scene):
    """A ball dropped (with some sideways speed) that bounces with a given restitution."""

    name = "bouncing_ball"
    tracked = "marker"
    start = ("drop_height", "lateral_velocity")
    default_duration = 2.0
    radius = 0.04
    contact_stiffness = 2.0e5  # 1/s^2, contact lasts ~ pi/sqrt(k) ~ 7 ms
    # A 7 ms contact spans only ~4 steps at 1/600 s, and the bounce height then depends
    # on where the impact falls between steps (restitution ripple of +-10 %). 1/2400 s
    # resolves the contact with ~17 steps and brings the ripple down to ~+-1 %, but the
    # ripple is a sawtooth in the impact phase: a tiny change of restitution or drop
    # height moves an impact across a step boundary and the bounce jumps by 2 %. That
    # makes the fitting loss jagged (narrow wells) and spoils forecasts of new clips.
    # So flight uses 1/2400 s and every step near or in contact is split into
    # ``contact_substeps`` smaller ones, which shrinks the sawtooth by the same factor.
    timestep = 1.0 / 2400.0
    contact_substeps = 16
    params = (
        ParamSpec("mass", 0.1, 0.01, 1.0, log=True, unit="kg"),
        ParamSpec("restitution", 0.7, 0.05, 0.95),
        ParamSpec("drop_height", 0.8, 0.2, 1.5, unit="m"),
        ParamSpec("lateral_velocity", 0.3, 0.0, 1.0, unit="m/s"),
        ParamSpec("air_drag", 0.01, 1e-4, 0.5, log=True, unit="N s/m"),
    )
    default_camera = CameraSpec(pos=(0.3, -1.7, 0.5), lookat=(0.3, 0.0, 0.42))

    @staticmethod
    def linear_damping_ratio(restitution: float) -> float:
        """Damping ratio of a *bilateral* spring-damper with coefficient of restitution e.

        For an underdamped oscillator e = exp(-zeta*pi/sqrt(1-zeta^2)), so
        zeta = -ln(e) / sqrt(pi^2 + ln(e)^2). A contact can only push, so the ball
        leaves the ground earlier than this model assumes and bounces higher;
        :meth:`damping_ratio` corrects for that numerically.
        """
        le = math.log(restitution)
        return -le / math.sqrt(math.pi**2 + le**2)

    @classmethod
    def measured_restitution(cls, zeta: float, impact_speed: float = 3.0) -> float:
        """Simulate one vertical impact (with gravity) at damping ratio ``zeta``; return v_out / v_in."""
        k = cls.contact_stiffness
        xml = f"""
<mujoco><option timestep="{cls.timestep:.12g}"/>
  <worldbody><geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 {cls.radius + 0.01}"><freejoint/>
      <geom type="sphere" size="{cls.radius}" mass="0.1" solref="{-k:.6g} {-2 * zeta * math.sqrt(k):.6g}"
            solimp="0.99 0.99 0.001"/>
    </body></worldbody></mujoco>"""
        model = mujoco.MjModel.from_xml_string(xml)
        model.opt.timestep = cls.timestep / cls.contact_substeps  # the whole test is near contact
        data = mujoco.MjData(model)
        data.qvel[2] = -impact_speed
        v_out = 0.0
        for _ in range(int(0.1 / model.opt.timestep)):
            mujoco.mj_step(model, data)
            v_out = max(v_out, data.qvel[2])
        return v_out / impact_speed

    @classmethod
    @functools.lru_cache(maxsize=1)
    def _restitution_table(cls) -> tuple[np.ndarray, np.ndarray]:
        zetas = np.concatenate([[0.0], np.geomspace(0.005, 1.2, 60)])  # monotone range
        es = np.array([cls.measured_restitution(z) for z in zetas])
        return zetas, es

    @classmethod
    def damping_ratio(cls, restitution: float) -> float:
        """Contact damping ratio that gives the requested coefficient of restitution.

        Inverts the simulated e(zeta) curve of the unilateral MuJoCo contact (cached).
        """
        zetas, es = cls._restitution_table()
        # es decreases with zeta; np.interp needs increasing x
        return float(np.interp(restitution, es[::-1], zetas[::-1]))

    def _body(self, p):
        # direct (negative) solref: reference acceleration = -k*penetration - b*velocity,
        # i.e. a mass-normalised spring-damper whose damping ratio sets the restitution
        zeta = self.damping_ratio(p["restitution"])
        damping = 2.0 * zeta * math.sqrt(self.contact_stiffness)
        return f"""
    <body name="ball" pos="0 0 {p['drop_height']}">
      <freejoint/>
      <geom name="ball" type="sphere" size="{self.radius}" mass="{p['mass']}" material="marker"
            solref="{-self.contact_stiffness:.6g} {-damping:.6g}" solimp="0.99 0.99 0.001"
            friction="0.5 0.005 0.0001"/>
      <site name="marker" size="0.005"/>
    </body>"""

    def _init(self, model, data, p):
        data.qvel[0] = p["lateral_velocity"]

    def _step(self, model, data, p):
        gap = data.qpos[2] - self.radius  # height of the ball's bottom above the floor
        reach = 2.0 * abs(data.qvel[2]) * self.timestep + 1e-4  # could touch within this step
        if gap > reach and data.ncon == 0:
            super()._step(model, data, p)
            return
        coarse = model.opt.timestep
        model.opt.timestep = coarse / self.contact_substeps
        for _ in range(self.contact_substeps):
            super()._step(model, data, p)
        model.opt.timestep = coarse

    def _control(self, model, data, p):
        # linear air drag, applied as an external force on the ball
        data.xfrc_applied[1, :3] = -p["air_drag"] * data.qvel[:3]


class RollingCylinder(Scene):
    """A cylinder launched rolling along x, slowed down by rolling resistance.

    Two points can be tracked: the red ``marker`` near the rim of the end cap facing the
    camera (rotation and translation), or the ``center`` of the can, halfway along its
    axis: the middle of a plain can's silhouette, which background subtraction finds
    without any marker (see docs/results/plain_can.md).

    ``incline`` (degrees, known from the capture) tilts the board: positive rolls downhill.
    """

    name = "rolling_cylinder"
    tracked = "marker"
    targets = ("marker", "center")
    start = ("initial_velocity", "incline")
    default_duration = 2.0
    radius = 0.04
    params = (
        ParamSpec("mass", 0.3, 0.05, 3.0, log=True, unit="kg"),
        ParamSpec("rolling_friction", 0.002, 1e-4, 0.02, log=True, unit="m"),
        ParamSpec("initial_velocity", 1.0, 0.3, 2.0, unit="m/s"),
        ParamSpec("incline", 0.0, -20.0, 20.0, unit="deg"),
    )
    default_camera = CameraSpec(pos=(0.8, -1.9, 0.45), lookat=(0.8, 0.0, 0.05))

    def _body(self, p):
        r = self.radius
        # cylinder axis is local z; rotate it onto world y so it rolls along x
        return f"""
    <body name="cylinder" {self.on_floor(p, r, (0.70710678, 0.70710678, 0.0, 0.0))}>
      <freejoint/>
      <geom name="cylinder" type="cylinder" size="{r} 0.06" mass="{p['mass']}" material="body"
            condim="6" friction="1.0 0.005 {p['rolling_friction']}"/>
      <geom name="marker_geom" type="sphere" size="0.012" pos="{0.7 * r} 0 0.062" material="marker"
            contype="0" conaffinity="0" mass="0"/>
      <site name="marker" pos="{0.7 * r} 0 0.062" size="0.005"/>
      <site name="center" pos="0 0 0" size="0.005"/>
    </body>"""

    def _init(self, model, data, p):
        v = p["initial_velocity"]
        data.qvel[0:3] = v * self.downhill(p)
        # pure rolling needs world angular velocity +v/r about y; free-joint angular
        # velocity is expressed in the body frame, where world +y is local -z (tilting
        # the board about y keeps it so)
        data.qvel[5] = -v / self.radius


class Pendulum(Scene):
    """A point-ish mass on a light rod swinging about a damped hinge with dry friction."""

    name = "pendulum"
    tracked = "marker"
    start = ("initial_angle",)
    default_duration = 4.0
    pivot_height = 1.0
    params = (
        ParamSpec("mass", 0.5, 0.05, 5.0, log=True, unit="kg"),
        ParamSpec("length", 0.5, 0.1, 1.0, unit="m"),
        ParamSpec("damping", 0.02, 1e-4, 1.0, log=True, unit="N m s/rad"),
        ParamSpec("frictionloss", 0.005, 1e-5, 0.1, log=True, unit="N m"),
        ParamSpec("initial_angle", 1.0, 0.1, 2.5, unit="rad"),
    )
    default_camera = CameraSpec(pos=(0.0, -1.4, 0.8), lookat=(0.0, 0.0, 0.72))

    def _body(self, p):
        L = p["length"]
        return f"""
    <body name="arm" pos="0 0 {self.pivot_height}">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="{p['damping']}"
             frictionloss="{p['frictionloss']}"/>
      <geom name="rod" type="capsule" fromto="0 0 0 0 0 {-L}" size="0.006" mass="0.001"
            material="body" contype="0" conaffinity="0"/>
      <geom name="bob" type="sphere" pos="0 0 {-L}" size="0.03" mass="{p['mass']}" material="marker"
            contype="0" conaffinity="0"/>
      <site name="marker" pos="0 0 {-L}" size="0.005"/>
    </body>"""

    def _init(self, model, data, p):
        data.qpos[0] = p["initial_angle"]


class TwoLinkArm(Scene):
    """A planar 2-link arm with position servos following a known joint command.

    By default the command is a fixed sinusoid (the synthetic clips). A real arm's take
    brings its own: the joint targets it was sent, as a table of times and angles
    (:meth:`with_command`). The arm then starts at rest at the table's first targets.
    ``link1`` / ``link2`` are the distances from joint to joint and from the second joint
    to the tracked point; they are measured with a ruler, not fitted.
    """

    name = "two_link_arm"
    tracked = "marker"
    default_duration = 3.0
    base_height = 0.8
    params = (
        ParamSpec("mass1", 0.5, 0.05, 3.0, log=True, unit="kg"),
        ParamSpec("mass2", 0.3, 0.05, 3.0, log=True, unit="kg"),
        ParamSpec("damping", 0.05, 1e-3, 1.0, log=True, unit="N m s/rad"),
        ParamSpec("kp", 10.0, 1.0, 100.0, log=True, unit="N m/rad"),
        ParamSpec("link1", 0.3, 0.05, 1.0, unit="m"),
        ParamSpec("link2", 0.3, 0.05, 1.0, unit="m"),
    )
    geometry = ("link1", "link2")
    default_camera = CameraSpec(pos=(0.1, -1.7, 0.75), lookat=(0.1, 0.0, 0.65))

    def __init__(self, times: Sequence[float] | None = None, targets: np.ndarray | None = None):
        if (times is None) != (targets is None):
            raise ValueError("give both the command's times and its joint targets, or neither")
        self.table: tuple[np.ndarray, np.ndarray] | None = None
        if times is not None:
            t = np.asarray(times, float)
            q = np.asarray(targets, float)
            if t.ndim != 1 or len(t) < 2:
                raise ValueError("the command needs at least 2 rows")
            if q.shape != (len(t), 2):
                raise ValueError(f"joint targets should be {len(t)} x 2 (q1, q2), got {q.shape}")
            if not np.all(np.isfinite(t)) or not np.all(np.isfinite(q)):
                raise ValueError("the command has missing or non-numeric values")
            if np.any(np.diff(t) <= 0):
                raise ValueError("the command's times must increase")
            # time 0 is the first command: the moment the arm is sent moving
            self.table = (t - t[0], q)

    @classmethod
    def with_command(cls, times: Sequence[float], targets: np.ndarray) -> "TwoLinkArm":
        """An arm that follows a recorded command (times in s, targets in rad, n x 2)."""
        return cls(times, targets)

    def command(self, t: float) -> tuple[float, float]:
        """Joint targets (rad) at time ``t``: the recorded table (held at its ends), else a
        known, fairly rich excitation."""
        if self.table is not None:
            times, q = self.table
            return float(np.interp(t, times, q[:, 0])), float(np.interp(t, times, q[:, 1]))
        q1 = 0.8 * math.sin(2 * math.pi * 0.5 * t)
        q2 = 0.6 * math.sin(2 * math.pi * 0.8 * t + 0.5)
        return q1, q2

    def _init(self, model, data, p):
        if self.table is not None:
            data.qpos[:2] = self.table[1][0]

    def _body(self, p):
        L1, L2 = p["link1"], p["link2"]
        return f"""
    <body name="base" pos="0 0 {self.base_height}">
      <geom type="cylinder" size="0.03 0.03" quat="0.70710678 0.70710678 0 0" material="body"
            contype="0" conaffinity="0"/>
      <body name="link1">
        <joint name="j1" type="hinge" axis="0 1 0" damping="{p['damping']}"/>
        <geom type="capsule" fromto="0 0 0 {L1} 0 0" size="0.015" mass="{p['mass1']}" material="body"
              contype="0" conaffinity="0"/>
        <body name="link2" pos="{L1} 0 0">
          <joint name="j2" type="hinge" axis="0 1 0" damping="{p['damping']}"/>
          <geom type="capsule" fromto="0 0 0 {L2} 0 0" size="0.012" mass="{p['mass2']}" material="body"
                contype="0" conaffinity="0"/>
          <geom name="marker_geom" type="sphere" pos="{L2} 0 0" size="0.022" material="marker" mass="0"
                contype="0" conaffinity="0"/>
          <site name="marker" pos="{L2} 0 0" size="0.005"/>
        </body>
      </body>
    </body>"""

    def _extra(self, p):
        return f"""
  <actuator>
    <position name="a1" joint="j1" kp="{p['kp']}"/>
    <position name="a2" joint="j2" kp="{p['kp']}"/>
  </actuator>"""

    def _control(self, model, data, p):
        data.ctrl[:] = self.command(data.time)


SCENES: dict[str, Scene] = {
    s.name: s for s in (SlidingBlock(), BouncingBall(), RollingCylinder(), Pendulum(), TwoLinkArm())
}


def get_scene(name: str) -> Scene:
    try:
        return SCENES[name]
    except KeyError:
        raise KeyError(f"unknown scene {name!r}; available: {sorted(SCENES)}") from None


# ---------------------------------------------------------------------------------------
# Backwards-compatible helpers from the project skeleton.
@dataclass
class SlidingBlockParams:
    mass: float = 1.0  # kg
    friction: float = 0.3  # sliding friction coefficient
    initial_velocity: float = 2.0  # m/s along x


def sliding_block_xml(p: SlidingBlockParams) -> str:
    return SlidingBlock().xml(vars(p))


def simulate_sliding_block(p: SlidingBlockParams, duration: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Roll out the scene; returns (times, xyz positions of the block)."""
    traj = SlidingBlock().rollout(vars(p), duration=duration, fps=120)
    return traj.t, traj.qpos[:, :3]
