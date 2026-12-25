"""Does a tilted slide help a joint friction fit? (synthetic)

A block's friction is fitted jointly from two pixel-tracked slides of the same block.
Four pairs of clips are compared, all with the same true friction:

* flat + flat        - two flat slides, launched at 1.5 and 2.2 m/s
* flat + 6° down     - one flat slide and one launched downhill on a 6° board
* flat + 6° up       - one flat slide and one launched uphill on a 6° board
* flat + 6° down, angle read as 6.5° - the downhill pair with the angle measured 0.5° off

On a board the block decelerates at g (mu cos(theta) - sin(theta)) downhill, so at the
same launch speed it slides longer and the track holds more frames that depend on mu;
uphill it stops sooner. The incline is known (``clip.json`` ``known``), never fitted,
so an error in the measured angle goes straight into mu: see :func:`friction_bias`.

Writes docs/results/incline_joint.md.

Usage:  python experiments/incline_joint.py [--seeds 5]
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from real2sim.identify import TIME_OFFSET, JointProblem, Problem, identify, laplace
from real2sim.render import project
from real2sim.scenes import get_scene

ROOT = Path(__file__).resolve().parents[1]
W, H = 320, 240
NOISE_PX = 0.5
FPS = 30
DURATION = 1.2
FRICTION = 0.3

# each clip: (launch speed m/s, true incline deg, incline written in clip.json deg)
PAIRS = {
    "flat + flat": [(1.5, 0.0, 0.0), (2.2, 0.0, 0.0)],
    "flat + 6° down": [(1.5, 0.0, 0.0), (1.5, 6.0, 6.0)],
    "flat + 6° up": [(1.5, 0.0, 0.0), (2.2, -6.0, -6.0)],
    "flat + 6° down, angle read as 6.5°": [(1.5, 0.0, 0.0), (1.5, 6.0, 6.5)],
}


def friction_bias(mu: float, true_deg: float, used_deg: float) -> float:
    """Friction a single tilted slide gives when its incline is written down wrong.

    The fit matches the deceleration g (mu cos t - sin t), so the fitted mu' solves
    mu' cos t' - sin t' = mu cos t - sin t (t the true angle, t' the one used).
    It ignores that the wrong angle also turns the slide's direction in 3D; against the
    simulator it is within 0.2 % downhill and 1.1 % uphill for a 0.5-1 degree error.
    """
    t, tu = math.radians(true_deg), math.radians(used_deg)
    return (mu * math.cos(t) - math.sin(t) + math.sin(tu)) / math.cos(tu)


def make_clip(speed: float, true_deg: float, used_deg: float, rng: np.random.Generator) -> Problem:
    scene = get_scene("sliding_block")
    cam = scene.default_camera
    n = int(round(DURATION * FPS)) + 1
    truth = {
        "friction": FRICTION,
        "initial_velocity": speed,
        "incline": true_deg,
        TIME_OFFSET: rng.uniform(-0.4, 0.4) / FPS,
    }
    world = Problem(scene, np.zeros((n, 3)), free=[], fps=FPS).predict(truth)
    px = project(cam, world, W, H) + rng.normal(0, NOISE_PX, size=(n, 2))
    free = ["friction", "initial_velocity", TIME_OFFSET]
    return Problem(scene, px, free=free, fixed={"incline": used_deg}, fps=FPS, camera=cam, image_size=(W, H))


def run(pair: str, seed: int, evals_per_dim: int = 600) -> dict:
    """600 evaluations per parameter: at 150 the 5-parameter fit stops 5 % off (loss 7x the
    converged one) while its Laplace interval already claims 0.6 %."""
    rng = np.random.default_rng(seed)
    clips = [make_clip(*c, rng) for c in PAIRS[pair]]
    joint = JointProblem(clips, ["friction"])
    result = identify(joint, max_evals=evals_per_dim * len(joint.specs), restarts=1, seed=seed)
    post = laplace(joint, result.u)
    mu = result.estimate["friction"]
    return {"friction": mu, "error": mu / FRICTION - 1, "std": post.std["friction"]}


def write_report(results: dict[str, list[dict]], seeds: int) -> None:
    lines = [
        "# A tilted slide in a joint friction fit (synthetic)",
        "",
        f"Friction {FRICTION} fitted jointly from two slides of the same block; each clip's launch",
        f"speed and sub-frame release time are fitted too. {W}×{H} pixel tracks at {FPS} fps with",
        f"{NOISE_PX} px noise, {DURATION} s per clip, {seeds} seeds.",
        "Reproduce: `python experiments/incline_joint.py`.",
        "",
        "| clips | median abs. error | worst error | ±1σ (Laplace, median) |",
        "|---|---|---|---|",
    ]
    for pair, runs in results.items():
        err = np.array([r["error"] for r in runs])
        std = np.median([r["std"] for r in runs])
        worst = err[np.argmax(np.abs(err))]
        lines.append(f"| {pair} | {100 * np.median(np.abs(err)):.2f} % | {100 * worst:+.2f} % | {100 * std:.2f} % |")
    single = friction_bias(FRICTION, 6.0, 6.5)
    lines += [
        "",
        f"A tilted slide alone with its angle read 0.5° too steep would give friction {single:.4f}",
        f"({100 * (single / FRICTION - 1):+.1f} %), from mu' cos t' - sin t' = mu cos t - sin t.",
        "",
    ]
    (ROOT / "docs/results/incline_joint.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    jobs = [(pair, s) for pair in PAIRS for s in range(args.seeds)]
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(run, *zip(*jobs)))
    results: dict[str, list[dict]] = {pair: [] for pair in PAIRS}
    for (pair, _), r in zip(jobs, out):
        results[pair].append(r)
    for pair, runs in results.items():
        print(pair, [f"{100 * r['error']:+.2f}%" for r in runs], flush=True)
    write_report(results, args.seeds)


if __name__ == "__main__":
    main()
