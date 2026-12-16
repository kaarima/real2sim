"""Does calibration help a policy work in the real world? A first sim-to-real test.

Two one-action tasks (``real2sim.policy``): push a block so it slides a target distance,
and drop a ball so its first bounce reaches a target height. The "real" world is the
simulator with hidden physics (block friction 0.55; ball restitution 0.55, air drag
0.05), seen once through a 30/60 fps camera with 0.5 px tracking noise and an unknown
sub-frame release time, with a start different from the task's. The policy is learned
from 300 simulated tries in five training simulators:

* default        - the scene's default physics (an uncalibrated simulator)
* wide DR        - every physics parameter uniform over its whole range
* calibrated     - the point estimate fitted on the real clip
* calibrated DR  - samples from the fit's posterior (2 sigma, at least +-2 % per sigma)
* true           - the hidden physics (the floor: what the policy class and the
                   simulator's own noise allow)

and is then run in the real world on 15 targets. Writes docs/results/policy_transfer.md
and docs/results/policy_transfer.png.

Usage:  python experiments/policy_transfer.py [--seeds 3] [--tries 300]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from real2sim.identify import TIME_OFFSET, Problem, identify, identify_curriculum, laplace
from real2sim.policy import TASKS, evaluate, train
from real2sim.randomize import Randomization
from real2sim.render import project
from real2sim.scenes import get_scene

ROOT = Path(__file__).resolve().parents[1]
W, H = 320, 240
NOISE_PX = 0.5
SUCCESS_CM = 2.0

CASES = {
    "push": dict(
        real={"friction": 0.55},
        known={},
        clip_start={"initial_velocity": 2.0},
        fps=30,
        duration=1.0,
        curriculum=None,
    ),
    "bounce": dict(
        real={"restitution": 0.55, "air_drag": 0.05},
        known={"mass": 0.1},
        clip_start={"drop_height": 1.0, "lateral_velocity": 0.3},
        fps=60,
        duration=2.0,
        curriculum=(0.4, 0.7, 1.0),
    ),
}
METHODS = ["default", "wide DR", "calibrated", "calibrated DR", "true"]


def calibrate(name: str, rng: np.random.Generator, seed: int):
    """Fit the physics on one tracked clip of the real world."""
    case = CASES[name]
    scene = get_scene(TASKS[name].scene_name)
    cam = scene.default_camera
    fps, n = case["fps"], int(round(case["duration"] * case["fps"])) + 1
    truth = {**case["known"], **case["real"], **case["clip_start"], TIME_OFFSET: rng.uniform(-0.4, 0.4) / fps}
    world = Problem(scene, np.zeros((n, 3)), free=[], fixed=case["known"], fps=fps).predict(truth)
    px = project(cam, world, W, H) + rng.normal(0, NOISE_PX, size=(n, 2))
    free = [*case["real"], *case["clip_start"], TIME_OFFSET]
    problem = Problem(scene, px, free=free, fixed=case["known"], fps=fps, camera=cam, image_size=(W, H))
    budget = 300 * len(free)
    if case["curriculum"]:
        res = identify_curriculum(problem, case["curriculum"], max_evals=budget, restarts=1, seed=seed)
    else:
        res = identify(problem, max_evals=budget, restarts=1, seed=seed)
    return res, laplace(problem, res.u)


def run(name: str, seed: int, tries: int) -> dict:
    case, task = CASES[name], TASKS[name]
    scene = task.scene
    rng = np.random.default_rng(seed)
    real = {**case["known"], **case["real"]}
    physics = list(case["real"])
    t0 = time.time()
    res, post = calibrate(name, rng, seed)
    calibrated = {**case["known"], **{k: res.estimate[k] for k in physics}}
    dr = Randomization.from_posterior(post, scene, names=physics, k=2.0, min_rel=0.02)
    dr.fixed = dict(case["known"])
    wide = Randomization.prior(scene, physics, fixed=case["known"])
    worlds = {
        "default": [{**scene.defaults(), **case["known"]}],
        "wide DR": wide.uniform(tries, rng=seed),
        "calibrated": [calibrated],
        "calibrated DR": dr.sample(tries, rng=seed),
        "true": [real],
    }
    targets = np.linspace(*task.targets, 15)
    out = {"errors": {}, "calibrated": calibrated, "ranges": dr.ranges(), "targets": targets}
    for m in METHODS:
        try:
            policy = train(task, worlds[m], n=tries, rng=seed)
            out["errors"][m] = evaluate(task, policy, real, targets)
        except RuntimeError:  # the training sim never reaches the targets
            out["errors"][m] = np.full(len(targets), np.nan)
    out["seconds"] = time.time() - t0
    return out


def summary(err: np.ndarray) -> tuple[float, float, float]:
    cm = 100 * np.abs(err)
    return float(np.nanmean(cm)), float(np.nanmax(cm)), float(np.mean(cm < SUCCESS_CM) * 100)


def write_report(results: dict, seeds: int, tries: int) -> None:
    lines = [
        "# Policy transfer: default vs calibrated simulator (synthetic real world)",
        "",
        "A policy maps a target (slide distance, first-bounce height) to one action (push",
        f"speed, drop height). It is learned from {tries} simulated tries in each training",
        "simulator, then run in the real world on 15 targets. The real world is the simulator",
        "with hidden physics, calibrated from one tracked clip (0.5 px noise, unknown sub-frame",
        f"release, a different start than the task). Mean over {seeds} seeds.",
        "Reproduce: `python experiments/policy_transfer.py`.",
        "",
        f"## Error in the real world (mean |error| cm / worst cm / % of targets within {SUCCESS_CM:g} cm)",
        "",
        "| task | " + " | ".join(METHODS) + " |",
        "|---|" + "---|" * len(METHODS),
    ]
    for name, runs in results.items():
        cells = []
        for m in METHODS:
            s = np.array([summary(r["errors"][m]) for r in runs])
            mean = np.nanmean(s, axis=0)
            cells.append(f"{mean[0]:.2g} / {mean[1]:.2g} / {mean[2]:.0f} %")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## What the calibration found (seed 0)", "", "| task | parameter | true | default | calibrated | DR range (2 sigma) |"]
    lines.append("|---|---|---|---|---|---|")
    for name, runs in results.items():
        r = runs[0]
        scene = TASKS[name].scene
        for k, v in CASES[name]["real"].items():
            lo, hi = r["ranges"][k]
            lines.append(f"| {name} | {k} | {v:.4g} | {scene.spec(k).default:.4g} | {r['calibrated'][k]:.4g} | {lo:.4g} – {hi:.4g} |")
    lines += ["", "![errors per target](policy_transfer.png)", ""]
    (ROOT / "docs/results/policy_transfer.md").write_text("\n".join(lines) + "\n")


def plot(results: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"default": "tab:red", "wide DR": "tab:orange", "calibrated": "tab:blue", "calibrated DR": "tab:green", "true": "k"}
    fig, axes = plt.subplots(1, len(results), figsize=(9, 3.2), dpi=110)
    for ax, (name, runs) in zip(np.atleast_1d(axes), results.items()):
        r = runs[0]
        for m in METHODS:
            ax.plot(100 * r["targets"], 100 * r["errors"][m], "o-", ms=3, color=colors[m], label=m, lw=1.2)
        ax.axhspan(-SUCCESS_CM, SUCCESS_CM, color="0.9", zorder=0)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xlabel("target (cm)")
        ax.set_ylabel("error in the real world (cm)")
        ax.set_title({"push": "Push a block to a distance", "bounce": "Drop a ball to a bounce height"}[name], fontsize=9)
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/results/policy_transfer.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tries", type=int, default=300)
    ap.add_argument("--tasks", nargs="*", default=list(CASES))
    args = ap.parse_args()
    results = {}
    for name in args.tasks:
        results[name] = []
        for seed in range(args.seeds):
            r = run(name, seed, args.tries)
            results[name].append(r)
            line = "  ".join(f"{m} {summary(r['errors'][m])[0]:.2f}" for m in METHODS)
            print(f"{name} seed {seed} ({r['seconds']:.0f} s): mean |err| cm  {line}", flush=True)
    write_report(results, args.seeds, args.tries)
    plot(results)


if __name__ == "__main__":
    main()
