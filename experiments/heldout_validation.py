"""Held-out validation on synthetic clips: calibrate on two clips, predict a third.

For each scene three clips of the same object are generated with different starts
(launch speed, drop height, release angle) and a random sub-frame release time, seen
through the scene's camera at 30 fps (60 fps for the ball) with 0.5 px tracking noise.
The physics is calibrated four ways and then used to predict clip C, whose start is
fitted on its first 25 % (see ``real2sim.validate``):

* default  - the scene's default parameters (an uncalibrated simulator)
* single A / single B - fitted on one clip
* joint A+B - one JointProblem over both clips
* true     - the true physics (the floor: what the noise and the warmup fit allow)

Writes docs/results/heldout.md and docs/results/heldout.png.

Usage:  python experiments/heldout_validation.py [--seeds 3] [--scenes ...]
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from real2sim.identify import TIME_OFFSET, JointProblem, Problem, identify, identify_curriculum
from real2sim.render import project
from real2sim.scenes import get_scene
from real2sim.validate import predict_heldout

ROOT = Path(__file__).resolve().parents[1]
W, H = 320, 240
NOISE_PX = 0.5

# physics (shared, unknown), known values, per-clip starts for clips A, B, C, fps, duration
CASES = {
    "sliding_block": dict(
        physics={"friction": 0.6},
        known={},
        starts=[{"initial_velocity": 1.5}, {"initial_velocity": 2.2}, {"initial_velocity": 3.0}],
        fps=30,
        duration=1.0,
    ),
    "rolling_cylinder": dict(
        physics={"rolling_friction": 0.004},
        known={},
        starts=[{"initial_velocity": 0.8}, {"initial_velocity": 1.2}, {"initial_velocity": 1.6}],
        fps=30,
        duration=2.0,
    ),
    "bouncing_ball": dict(
        physics={"restitution": 0.6, "air_drag": 0.02},
        known={"mass": 0.1},
        starts=[
            {"drop_height": 0.6, "lateral_velocity": 0.2},
            {"drop_height": 1.0, "lateral_velocity": 0.4},
            {"drop_height": 1.3, "lateral_velocity": 0.3},
        ],
        fps=60,
        duration=2.0,
    ),
    "pendulum": dict(
        physics={"length": 0.45, "damping": 0.03, "frictionloss": 0.01},
        known={"mass": 0.5},
        starts=[{"initial_angle": 1.6}, {"initial_angle": 0.4}, {"initial_angle": 1.0}],
        fps=30,
        duration=4.0,
    ),
}
CURRICULUM = {"bouncing_ball": (0.4, 0.7, 1.0)}
METHODS = ["default", "single A", "single B", "joint A+B", "true"]


def make_clip(name: str, start: dict, rng: np.random.Generator) -> tuple[Problem, np.ndarray]:
    """Pixel-track Problem for one clip (with its true world track for reference)."""
    case = CASES[name]
    scene = get_scene(name)
    cam = scene.default_camera
    fps, duration = case["fps"], case["duration"]
    n = int(round(duration * fps)) + 1
    truth = {**case["known"], **case["physics"], **start, TIME_OFFSET: rng.uniform(-0.4, 0.4) / fps}
    world = Problem(scene, np.zeros((n, 3)), free=[], fixed=case["known"], fps=fps).predict(truth)
    px = project(cam, world, W, H) + rng.normal(0, NOISE_PX, size=(n, 2))
    free = [*case["physics"], *start, TIME_OFFSET]
    problem = Problem(scene, px, free=free, fixed=case["known"], fps=fps, camera=cam, image_size=(W, H))
    return problem, world


def fit(name: str, problem, seed: int, evals_per_dim: int):
    """CMA-ES budget grows with the number of free parameters: a joint fit has the
    physics plus a start and a time offset per clip, and stopped early (800 evals for
    7 parameters) it lands well above the noise floor."""
    max_evals = evals_per_dim * len(problem.specs)
    if name in CURRICULUM:
        return identify_curriculum(problem, CURRICULUM[name], max_evals=max_evals, restarts=1, seed=seed)
    return identify(problem, max_evals=max_evals, restarts=1, seed=seed)


def run(name: str, seed: int, evals_per_dim: int) -> dict:
    case = CASES[name]
    scene = get_scene(name)
    rng = np.random.default_rng(seed)
    clips = [make_clip(name, s, rng) for s in case["starts"]]
    (a, _), (b, _), (c, world_c) = clips
    shared = list(case["physics"])
    physics = {
        "default": {k: scene.spec(k).default for k in shared},
        "true": dict(case["physics"]),
    }
    t0 = time.time()
    for label, p in (("single A", a), ("single B", b)):
        physics[label] = {k: fit(name, p, seed, evals_per_dim).estimate[k] for k in shared}
    joint = JointProblem([a, b], shared)
    physics["joint A+B"] = joint.shared_params(fit(name, joint, seed, evals_per_dim).estimate)
    out = {"physics": physics, "future_px": {}, "future_cm": {}, "final_cm": {}, "pred_world": {}}
    world_problem = replace(c, observed=world_c, camera=None)
    w = None
    for m in METHODS:
        held = predict_heldout(c, physics[m], warmup=0.25, max_evals=400, seed=seed)
        pred_w = world_problem.predict(held.params)
        w = held.warmup_frames
        err = np.linalg.norm(pred_w[w:] - world_c[w:], axis=1)
        out["future_px"][m] = held.rmse_future
        out["future_cm"][m] = 100 * float(np.sqrt(np.mean(err**2)))
        out["final_cm"][m] = 100 * float(err[-1])
        out["pred_world"][m] = pred_w
    out["world_c"], out["warmup"], out["fps"] = world_c, w, case["fps"]
    out["seconds"] = time.time() - t0
    return out


def fmt(x: float) -> str:
    return f"{x:.3g}" if abs(x) < 100 else f"{x:.0f}"


def write_report(results: dict, seeds: int) -> None:
    lines = [
        "# Held-out validation (synthetic clips)",
        "",
        "Calibrate on clips A and B of an object, then predict clip C, started differently.",
        "C's own start (launch speed, drop height, release angle, sub-frame release time) is",
        "fitted on its first 25 % with the physics fixed; the rest is a prediction. 320×240",
        f"pixel tracks with {NOISE_PX} px noise, median over {seeds} seeds.",
        "Reproduce: `python experiments/heldout_validation.py`.",
        "",
        "## Prediction error on the unseen 75 % of clip C (world RMS, cm)",
        "",
        "| scene | " + " | ".join(METHODS) + " |",
        "|---|" + "---|" * len(METHODS),
    ]
    for name, runs in results.items():
        row = [fmt(float(np.median([r["future_cm"][m] for r in runs]))) for m in METHODS]
        lines.append(f"| {name} | " + " | ".join(row) + " |")
    lines += ["", "Same in pixels (what the fit sees):", "", "| scene | " + " | ".join(METHODS) + " |"]
    lines.append("|---|" + "---|" * len(METHODS))
    for name, runs in results.items():
        row = [fmt(float(np.median([r["future_px"][m] for r in runs]))) for m in METHODS]
        lines.append(f"| {name} | " + " | ".join(row) + " |")
    lines += ["", "## Calibrated physics (seed 0)", "", "| scene | parameter | true | default | single A | single B | joint A+B |"]
    lines.append("|---|---|---|---|---|---|---|")
    for name, runs in results.items():
        ph = runs[0]["physics"]
        for k in ph["true"]:
            vals = [ph[m][k] for m in ["true", "default", "single A", "single B", "joint A+B"]]
            lines.append(f"| {name} | {k} | " + " | ".join(f"{v:.4g}" for v in vals) + " |")
    lines += ["", "![held-out pendulum](heldout.png)", ""]
    (ROOT / "docs/results/heldout.md").write_text("\n".join(lines) + "\n")


def plot(result: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    world = result["world_c"]
    t = np.arange(len(world)) / result["fps"]
    w = result["warmup"]
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=110)
    ax.plot(t, 100 * world[:, 0], color="k", lw=2.5, label="clip C (truth)")
    styles = {"default": ("tab:red", "--"), "single A": ("tab:orange", ":"), "single B": ("tab:purple", ":"), "joint A+B": ("tab:green", "-")}
    for m, (c, ls) in styles.items():
        ax.plot(t, 100 * result["pred_world"][m][:, 0], color=c, ls=ls, lw=1.5, label=m)
    ax.axvspan(0, t[w], color="0.9", zorder=0)
    ax.text(t[w] / 2, ax.get_ylim()[1] * 0.85, "warmup", ha="center", fontsize=8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("bob x (cm)")
    ax.set_title("Pendulum: predicting a new release angle from two calibration swings")
    ax.legend(fontsize=7, ncol=5, loc="lower center")
    fig.tight_layout()
    fig.savefig(ROOT / "docs/results/heldout.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--scenes", nargs="*", default=list(CASES))
    ap.add_argument("--evals-per-dim", type=int, default=300)
    args = ap.parse_args()
    results = {}
    for name in args.scenes:
        results[name] = []
        for seed in range(args.seeds):
            r = run(name, seed, args.evals_per_dim)
            results[name].append(r)
            print(name, seed, f"{r['seconds']:.0f}s", json.dumps({m: round(v, 2) for m, v in r["future_cm"].items()}))
    write_report(results, args.seeds)
    if "pendulum" in results:
        plot(results["pendulum"][0])


if __name__ == "__main__":
    main()
