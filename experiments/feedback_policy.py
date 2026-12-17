"""Does feedback make up for a wrong simulator? Push a block onto a mark in two pushes.

The real world is the push case of ``policy_transfer.py``: a block with hidden friction
0.55, calibrated from one noisy 30 fps clip. The robot's push speed has 3 % execution
noise (6 % on the slide). Marks are 0.3-1.2 m away. An inverse policy is learned from
300 simulated tries in each training simulator (default, wide DR, calibrated,
calibrated DR, true) and driven by four controllers (``real2sim.feedback``):

* 1 push         - open loop, the whole distance at once
* 2 pushes       - half the remaining distance, look, push the rest
* 2 + adapt      - the same, and the second push is planned with the real/sim slide
                   ratio measured on the first
* 2 + adapt + reserve - the first push stops short by 2 sigma of the slide's
                   uncertainty, as the training simulator sees it (its worlds' spread
                   and the execution noise; the calibrated point uses its posterior)

Writes docs/results/feedback_policy.md and docs/results/feedback_policy.png.

Usage:  python experiments/feedback_policy.py [--seeds 3] [--tries 300]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from policy_transfer import CASES, calibrate  # same real world and calibration as the one-push test
from real2sim.feedback import PUSH_ANY, FeedbackController, evaluate_feedback, reserve_for, slide_spread
from real2sim.policy import train
from real2sim.randomize import Randomization

ROOT = Path(__file__).resolve().parents[1]
NOISE = 0.03
MARKS = np.linspace(0.3, 1.2, 15)
SUCCESS_CM = 2.0
SIMS = ["default", "wide DR", "calibrated", "calibrated DR", "true"]
CONTROLLERS = ["1 push", "2 pushes", "2 + adapt", "2 + adapt + reserve"]


def run(seed: int, tries: int) -> dict:
    case, scene = CASES["push"], PUSH_ANY.scene
    rng = np.random.default_rng(seed)
    real = dict(case["real"])
    t0 = time.time()
    res, post = calibrate("push", rng, seed)
    calibrated = {"friction": res.estimate["friction"]}
    dr = Randomization.from_posterior(post, scene, names=["friction"], k=2.0, min_rel=0.02)
    worlds = {
        "default": [scene.defaults()],
        "wide DR": Randomization.prior(scene, ["friction"]).uniform(tries, rng=seed),
        "calibrated": [calibrated],
        "calibrated DR": dr.sample(tries, rng=seed),
        "true": [real],
    }
    # what each simulator believes about a push's spread (the calibrated point knows its posterior)
    spread_worlds = {**worlds, "calibrated": worlds["calibrated DR"]}
    out = {"episodes": {}, "reserve": {}, "calibrated": calibrated["friction"], "seconds": 0.0}
    for s in SIMS:
        try:
            policy = train(PUSH_ANY, worlds[s], n=tries, rng=seed)
        except RuntimeError:
            continue
        sim = worlds[s][:20]  # the simulator's prediction of a push: mean slide over its worlds
        rel = slide_spread(PUSH_ANY, spread_worlds[s][:40], 2.0, noise=NOISE)
        out["reserve"][s] = reserve_for(rel)
        ctrls = {
            "1 push": FeedbackController(policy, pushes=1),
            "2 pushes": FeedbackController(policy, pushes=2),
            "2 + adapt": FeedbackController(policy, pushes=2, adapt=True, sim=sim),
            "2 + adapt + reserve": FeedbackController(policy, pushes=2, adapt=True, reserve=out["reserve"][s], sim=sim),
        }
        for c, ctrl in ctrls.items():  # same execution noise draws for every controller
            out["episodes"][s, c] = evaluate_feedback(ctrl, real, MARKS, noise=NOISE, rng=1000 + seed)
    out["seconds"] = time.time() - t0
    return out


def summary(eps) -> tuple[float, float, float]:
    cm = 100 * np.abs([e.error for e in eps])
    return float(cm.mean()), float(np.mean(cm < SUCCESS_CM) * 100), float(np.mean([e.overshot() for e in eps]) * 100)


def write_report(runs: list[dict], seeds: int, tries: int) -> None:
    lines = [
        "# A policy with feedback: push a block onto a mark in two pushes",
        "",
        "The block (hidden friction 0.55) must stop on a mark 0.3–1.2 m away. The robot's push",
        f"speed has {NOISE:.0%} execution noise. An inverse policy learned from {tries} simulated",
        "tries in each training simulator is run open loop (1 push) or closed loop (2 pushes,",
        "looking where the block stopped). `adapt` plans the second push with the real/sim",
        "slide ratio measured on the first; `reserve` makes the first push stop short by 2",
        "sigma of the slide's uncertainty as the training simulator sees it. A block can't be",
        "pulled back: overshoot = ended more than 1 cm past the mark.",
        f"Mean over {seeds} seeds × {len(MARKS)} marks. Reproduce: `python experiments/feedback_policy.py`.",
        "",
        f"## Mean |error| cm / % within {SUCCESS_CM:g} cm / % overshoot",
        "",
        "| training sim | " + " | ".join(CONTROLLERS) + " | reserve |",
        "|---|" + "---|" * (len(CONTROLLERS) + 1),
    ]
    for s in SIMS:
        cells = []
        for c in CONTROLLERS:
            eps = [e for r in runs if (s, c) in r["episodes"] for e in r["episodes"][s, c]]
            if not eps:
                cells.append("–")
                continue
            m, ok, over = summary(eps)
            cells.append(f"{m:.2g} / {ok:.0f} % / {over:.0f} %")
        res = np.mean([r["reserve"][s] for r in runs if s in r["reserve"]])
        lines.append(f"| {s} | " + " | ".join(cells) + f" | {res:.0%} |")
    cal = ", ".join(f"{r['calibrated']:.3f}" for r in runs)
    lines += ["", f"Calibrated friction per seed: {cal} (true 0.55, default 0.3).", ""]
    lines += ["![final error per mark](feedback_policy.png)", ""]
    (ROOT / "docs/results/feedback_policy.md").write_text("\n".join(lines) + "\n")


def plot(run0: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"default": "tab:red", "wide DR": "tab:orange", "calibrated": "tab:blue", "calibrated DR": "tab:green", "true": "k"}
    show = ["1 push", "2 pushes", "2 + adapt + reserve"]
    fig, axes = plt.subplots(1, len(show), figsize=(10, 3.2), dpi=110, sharey=True)
    for ax, c in zip(axes, show):
        for s in SIMS:
            if (s, c) not in run0["episodes"]:
                continue
            err = [100 * e.error for e in run0["episodes"][s, c]]
            ax.plot(100 * MARKS, err, "o-", ms=3, lw=1.1, color=colors[s], label=s)
        ax.axhspan(-SUCCESS_CM, SUCCESS_CM, color="0.9", zorder=0)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("mark (cm)")
        ax.set_ylim(-60, 30)
    axes[0].set_ylabel("final error (cm, + = past the mark)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/results/feedback_policy.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tries", type=int, default=300)
    args = ap.parse_args()
    runs = []
    for seed in range(args.seeds):
        r = run(seed, args.tries)
        runs.append(r)
        line = "  ".join(f"{s}: {summary(r['episodes'][s, '2 + adapt + reserve'])[0]:.2f}" for s in SIMS if (s, "1 push") in r["episodes"])
        print(f"seed {seed} ({r['seconds']:.0f} s) 2+adapt+reserve mean |err| cm  {line}", flush=True)
    write_report(runs, args.seeds, args.tries)
    plot(runs[0])


if __name__ == "__main__":
    main()
