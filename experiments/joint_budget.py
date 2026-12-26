"""Is the default joint-fit budget enough for many parameters? (synthetic)

``run_object`` gives CMA-ES ``evals_per_param`` evaluations per free parameter. A joint
fit of N slides of one block has 1 + 2N parameters: the shared friction plus each clip's
launch speed and sub-frame release time. This fits 2, 3 and 4 slides (5, 7 and 9
parameters) at several budgets and reports how far the friction lands from the truth
and how far the loss is from the best loss any budget reached on the same clips.

Writes docs/results/joint_budget.md.

Usage:  python experiments/joint_budget.py [--seeds 5]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from real2sim.identify import TIME_OFFSET, JointProblem, Problem, identify
from real2sim.render import project
from real2sim.scenes import get_scene

ROOT = Path(__file__).resolve().parents[1]
W, H = 320, 240
NOISE_PX = 0.5
FPS = 30
DURATION = 1.2
FRICTION = 0.3
SPEEDS = [1.3, 1.7, 2.1, 2.5]
CLIP_COUNTS = [2, 3, 4]
BUDGETS = [150, 300, 600, 1000]


def make_clip(speed: float, rng: np.random.Generator) -> Problem:
    scene = get_scene("sliding_block")
    cam = scene.default_camera
    n = round(DURATION * FPS) + 1
    truth = {"friction": FRICTION, "initial_velocity": speed, TIME_OFFSET: rng.uniform(-0.4, 0.4) / FPS}
    world = Problem(scene, np.zeros((n, 3)), free=[], fps=FPS).predict(truth)
    px = project(cam, world, W, H) + rng.normal(0, NOISE_PX, size=(n, 2))
    free = ["friction", "initial_velocity", TIME_OFFSET]
    return Problem(scene, px, free=free, fps=FPS, camera=cam, image_size=(W, H))


def run(clips: int, seed: int, per_param: int) -> dict:
    """Same clips for every budget of one (clips, seed): the rng depends on those only."""
    rng = np.random.default_rng(1000 * clips + seed)
    joint = JointProblem([make_clip(v, rng) for v in SPEEDS[:clips]], ["friction"])
    res = identify(joint, max_evals=per_param * len(joint.specs), restarts=1, seed=seed)
    mu = res.estimate["friction"]
    return {"params": len(joint.specs), "error": mu / FRICTION - 1, "loss": res.loss, "evals": res.evals}


def summarize(results: dict[tuple[int, int, int], dict], seeds: int) -> list[list[str]]:
    """One row per (clips, budget): median and worst friction error, and the worst loss
    ratio to the best loss reached by any budget on the same clips (1.00 = converged)."""
    rows = []
    for n in CLIP_COUNTS:
        best = {s: min(results[n, s, b]["loss"] for b in BUDGETS) for s in range(seeds)}
        for b in BUDGETS:
            runs = [results[n, s, b] for s in range(seeds)]
            err = np.array([r["error"] for r in runs])
            ratio = max(r["loss"] / best[s] for s, r in enumerate(runs))
            worst = err[np.argmax(np.abs(err))]
            rows.append(
                [
                    str(n),
                    str(runs[0]["params"]),
                    str(b),
                    f"{100 * np.median(np.abs(err)):.2f} %",
                    f"{100 * worst:+.2f} %",
                    f"{ratio:.2f}",
                ]
            )
    return rows


def write_report(rows: list[list[str]], seeds: int) -> None:
    lines = [
        "# Joint-fit budget per parameter (synthetic)",
        "",
        f"Friction {FRICTION} fitted jointly from 2-4 flat slides of one block (launch speeds",
        f"{', '.join(str(v) for v in SPEEDS)} m/s); each clip's speed and sub-frame release time",
        f"are fitted too. {W}×{H} pixel tracks at {FPS} fps with {NOISE_PX} px noise, {seeds} seeds,",
        "CMA-ES with one restart; the budget is per run and per free parameter.",
        "Loss ratio: worst run's loss over the best loss any budget reached on the same clips.",
        "Reproduce: `python experiments/joint_budget.py`.",
        "",
        "| clips | parameters | evals / parameter | median abs. error | worst error | worst loss ratio |",
        "|---|---|---|---|---|---|",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    (ROOT / "docs/results/joint_budget.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    jobs = [(n, s, b) for n in CLIP_COUNTS for s in range(args.seeds) for b in BUDGETS]
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(run, *zip(*jobs)))
    results = dict(zip(jobs, out))
    rows = summarize(results, args.seeds)
    for r in rows:
        print(" | ".join(r), flush=True)
    write_report(rows, args.seeds)


if __name__ == "__main__":
    main()
