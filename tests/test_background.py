import numpy as np
import pytest

from real2sim.background import (
    Subtractor,
    background_model,
    blobs,
    core,
    label,
    opening,
    track_moving,
)
from test_render import needs_gl

H, W = 120, 160
FLOOR = np.array([150.0, 140.0, 120.0])


def _flood_labels(mask):
    """Reference: 8-connected components by flood fill, as sets of pixels."""
    seen, comps = np.zeros_like(mask), []
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        stack, comp = [(y, x)], set()
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            comp.add((cy, cx))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        comps.append(frozenset(comp))
    return set(comps)


@pytest.mark.parametrize("seed", range(4))
def test_labels_match_a_flood_fill(seed):
    mask = np.random.default_rng(seed).random((30, 40)) < 0.35
    lab, n = label(mask)
    mine = {frozenset(zip(*np.nonzero(lab == c))) for c in range(1, n + 1)}
    assert mine == _flood_labels(mask)
    assert label(np.zeros((5, 5), bool))[1] == 0


def _disc(u, v, r, ss=4):
    """Anti-aliased disc coverage (0..1), centre (u, v) with pixel centres at +0.5."""
    yy, xx = np.mgrid[0 : H * ss, 0 : W * ss]
    inside = ((xx + 0.5) / ss - u) ** 2 + ((yy + 0.5) / ss - v) ** 2 <= r**2
    return inside.reshape(H, ss, W, ss).mean((1, 3))


def test_core_drops_a_string_hanging_off_a_ball():
    ball = _disc(80.3, 60.7, 7) > 0.5
    with_string = ball.copy()
    with_string[10:55, 79:82] = True  # 3 px wide string from above
    ys, xs = np.nonzero(core(with_string))
    assert xs.mean() + 0.5 == pytest.approx(80.3, abs=0.2)
    assert ys.mean() + 0.5 == pytest.approx(60.7, abs=0.2)
    assert not opening(np.eye(20, dtype=bool)).any()  # a 1 px line goes away


def test_shadows_are_not_foreground_but_objects_are():
    bg = np.broadcast_to(FLOOR, (H, W, 3)).copy()
    img = bg.copy()
    img[10:30, 10:40] = 0.5 * FLOOR  # shadow: darker, same colour
    img[60:80, 60:80] = [200, 60, 40]  # red object
    img[60:80, 100:120] = 0.5 * FLOOR * [1.0, 1.0, 1.6]  # dark but bluish: an object
    sub = Subtractor(bg, sigma=2.0)
    m = sub.mask(img)
    assert not m[10:30, 10:40].any()
    assert m[60:80, 60:80].all() and m[60:80, 100:120].all()
    assert Subtractor(bg, 2.0, shadows=False).mask(img)[10:30, 10:40].all()


def _clip(path, radius=6.0, colour=(230, 200, 40), string_to=None, shadow=True, noise=2.0, seed=0):
    """A ball over a textured floor, with an optional string up to ``string_to`` and a
    shadow on the floor row below it; Gaussian sensor noise."""
    rng = np.random.default_rng(seed)
    floor = FLOOR * (0.85 + 0.3 * np.kron(rng.random((H // 10, W // 10)), np.ones((10, 10))))[..., None]
    out = []
    for u, v in path:
        img = floor.copy()
        if shadow:
            sh = _disc(u, 105.0, radius * 1.4)[..., None] * 0.5
            img = img * (1 - sh)
        if string_to is not None:
            top, bot = int(string_to[1]), int(v)
            img[top:bot, int(u) - 1 : int(u) + 1] = [40, 40, 60]
        a = _disc(u, v, radius)[..., None]
        img = img * (1 - a) + a * np.asarray(colour, float)
        img = img + rng.normal(0, noise, img.shape)
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return np.array(out)


def _drop_path(rest=15, n=45, stay=0):
    """Ball dropped at 30 fps, bouncing on a floor at v = 90 px, drifting right."""
    v, vel, path = 30.0, 0.0, []
    for i in range(n):
        u = 50 + 40 * i / 30.0
        path.append((u, v))
        for _ in range(100):  # small steps, enough for a test trajectory
            vel += 600.0 * (1 / 3000)
            v += vel * (1 / 3000)
            if v > 90 and vel > 0:
                v, vel = 180 - v, -0.7 * vel
    path = np.array(path)
    return np.concatenate([np.repeat(path[:1], rest, 0), path, np.repeat(path[-1:], stay, 0)]) + [0.21, 0.37]


def test_tracks_a_plain_ball_with_its_shadow_to_a_quarter_pixel():
    path = _drop_path()
    tr = track_moving(_clip(path), 30.0)
    assert tr.found.all()
    err = np.linalg.norm(tr.raw - path, axis=1)
    assert err.mean() < 0.25 and err.max() < 0.6


def test_string_and_end_rest_do_not_pull_the_track():
    """A bob on a string, and an object that stops early and then sits still for most
    of the clip: the plain median would make it part of the background."""
    path = _drop_path(stay=80)
    frames = _clip(path, string_to=(0, 5))
    bg, _ = background_model(frames)
    empty = _clip(path[:1] * 0 - 50, noise=0.0)[0].astype(float)  # ball out of view
    v, u = int(path[-1, 1]), int(path[-1, 0])
    assert np.abs(bg[v - 3 : v + 4, u - 3 : u + 4] - empty[v - 3 : v + 4, u - 3 : u + 4]).max() < 10
    tr = track_moving(frames, 30.0)
    assert tr.found.all()
    err = np.linalg.norm(tr.raw - path, axis=1)
    assert err.mean() < 0.3 and err.max() < 1.0


def test_start_point_picks_the_object_and_offset_is_kept():
    path = _drop_path()
    frames = _clip(path, shadow=False)
    point = path[0] + [0.0, -6.0]  # top of the ball, not its centre
    tr = track_moving(frames, 30.0, start=tuple(point), keep_offset=True)
    assert np.abs(tr.raw - (path + [0.0, -6.0])).max() < 0.6
    assert blobs(np.zeros((4, 4), bool)) == []


@needs_gl
@pytest.mark.parametrize("name", ["bouncing_ball", "pendulum"])
def test_rendered_plain_objects_are_tracked_without_colour(name):
    """The red marker repainted a plain yellow: no colour cue is used, the pendulum's rod
    and the ball's shadow are in view."""
    from real2sim.render import synthetic_video
    from real2sim.scenes import get_scene

    frames, _, px = synthetic_video(get_scene(name), duration=1.5, fps=30, marker_rgba=(0.95, 0.75, 0.1, 1))
    tr = track_moving(frames, 30.0)
    assert tr.found.all()
    err = np.linalg.norm(tr.raw - px, axis=1)
    assert err.mean() < 0.5 and err.max() < 1.2


@needs_gl
def test_rendered_plain_can_is_tracked_at_the_middle_of_its_axis():
    """A rolling can painted all blue (its marker too): the silhouette's middle is the
    projection of the can's centre (an affine view keeps the cylinder's point symmetry),
    not of the end cap facing the camera."""
    from real2sim.render import project, synthetic_video
    from real2sim.scenes import get_scene

    scene = get_scene("rolling_cylinder")
    params = {"rolling_friction": 0.004, "initial_velocity": 1.3}
    frames, traj, px = synthetic_video(
        scene, params, duration=1.5, fps=30, marker_rgba=(0.25, 0.35, 0.55, 1), target="center"
    )
    frames = np.concatenate([np.repeat(frames[:1], 10, 0), frames])  # at rest first: a clean background
    tr = track_moving(frames, 30.0)
    assert tr.found.all()
    err = np.linalg.norm(tr.raw[10:] - px, axis=1)
    assert err.mean() < 0.6 and err.max() < 1.5
    cap = traj.pos + [0.0, -0.06, 0.0]  # the end cap's middle: clearly worse
    assert np.linalg.norm(tr.raw[10:] - project(scene.default_camera, cap, 320, 240), axis=1).mean() > 3 * err.mean()
