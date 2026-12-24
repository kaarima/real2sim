"""Inclined board for the sliding and rolling scenes (``incline`` in degrees)."""

import math

import numpy as np
import pytest

from real2sim.data import ClipMeta
from real2sim.scenes import get_scene, incline_quat, quat_mul

G = 9.81


def test_incline_quat_turns_the_normal_towards_plus_x():
    q = incline_quat(30.0)
    # rotate z by q: (sin 30, 0, cos 30)
    w, x, y, z = q
    rz = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    np.testing.assert_allclose(rz, [0.5, 0.0, math.sqrt(3) / 2], atol=1e-12)
    np.testing.assert_allclose(quat_mul(incline_quat(10.0), incline_quat(20.0)), q, atol=1e-12)


@pytest.mark.parametrize("name", ["sliding_block", "rolling_cylinder"])
def test_incline_is_a_known_start_value_not_physics(name):
    scene = get_scene(name)
    assert "incline" in scene.start
    assert "incline" not in scene.physics()
    assert scene.defaults()["incline"] == 0.0
    # clip.json can give it as a known quantity
    ClipMeta(scene=name, fps=60, known={"incline": 4.0}, free=[scene.physics()[-1]])


def test_flat_floor_keeps_its_old_model():
    scene = get_scene("sliding_block")
    assert 'name="floor"' in scene.xml() and "quat" not in scene.xml().split('name="floor"')[1].split("/>")[0]
    tr = scene.rollout(duration=0.5)
    np.testing.assert_allclose(tr.pos[:, 1], 0.0, atol=1e-9)


@pytest.mark.parametrize("deg", [5.0, -5.0])
def test_block_stops_where_friction_and_gravity_along_the_slope_predict(deg):
    scene = get_scene("sliding_block")
    p = {"incline": deg, "friction": 0.3, "initial_velocity": 2.0}
    tr = scene.rollout(p, duration=1.5)
    a = math.radians(deg)
    decel = G * (0.3 * math.cos(a) - math.sin(a))
    along = (tr.pos - tr.pos[0]) @ scene.downhill(scene.resolve(p))
    assert along[-1] == pytest.approx(2.0**2 / (2 * decel), rel=0.01)
    # it stays on the board: no motion across the surface
    normal = (tr.pos - tr.pos[0]) @ scene.floor_normal(scene.resolve(p))
    assert np.ptp(normal) < 3e-3


@pytest.mark.parametrize("name,height", [("sliding_block", 0.05), ("rolling_cylinder", 0.04)])
def test_body_starts_resting_on_the_tilted_board(name, height):
    import mujoco

    scene = get_scene(name)
    model, data, p = scene.build({"incline": 8.0})
    body = model.body(1).id
    gap = data.xpos[body] @ scene.floor_normal(p)
    assert gap == pytest.approx(height, abs=1e-6)
    mujoco.mj_step(model, data)
    assert np.linalg.norm(data.qvel[:3]) == pytest.approx(p["initial_velocity"], rel=0.01)


def test_cylinder_speeds_up_downhill_by_two_thirds_g_sin():
    # a solid cylinder rolling without slip: a = (2/3) g sin(theta), on top of the
    # rolling resistance the flat run shows
    scene = get_scene("rolling_cylinder")

    def accel(deg):
        tr = scene.rollout({"incline": deg}, duration=1.0, target="center")
        s = tr.pos @ scene.downhill(scene.resolve({"incline": deg}))
        return np.polyfit(tr.t, s, 2)[0] * 2

    extra = accel(3.0) - accel(0.0)
    assert extra == pytest.approx(2 / 3 * G * math.sin(math.radians(3.0)), rel=0.1)
