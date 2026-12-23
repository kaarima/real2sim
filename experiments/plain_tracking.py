"""Tracking without the red marker: how close each tracker gets, and what it does to the fit.

Each scene is rendered with hidden physics, once with the red marker and once with
the marker repainted (a plain yellow or white ball or bob; the block's and the can's
marker painted their own blue, so nothing marks them). Every clip starts with 0.5 s at rest, as
the capture guide asks, and gets Gaussian sensor noise (sigma 2 grey levels). Trackers:

* marker: the colour tracker on the red clip (reference)
* appearance: the learned correlation filter from the true first-frame point
* background: background subtraction, no click (the block: its first-frame point, with
  the offset kept, because the sim tracks its top face, not the middle of what is seen;
  the can: the middle of its silhouette, fitted as the can's centre, ``target="center"``)

Each track is fitted from the release on with the scene's usual free parameters.
Writes docs/results/plain_tracking.md and docs/results/plain_tracking.png.

Usage:  MUJOCO_GL=egl python experiments/plain_tracking.py [--evals 600]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

from real2sim.appearance import track_object  # noqa: E402
from real2sim.background import track_moving  # noqa: E402
from real2sim.pipeline import calibrate_from_track  # noqa: E402
from real2sim.render import synthetic_video  # noqa: E402
from real2sim.scenes import get_scene  # noqa: E402
from real2sim.tracking import track_marker  # noqa: E402

FPS, W, H, REST, NOISE = 30.0, 320, 240, 15, 2.0
ROOT = Path(__file__).resolve().parents[1]
BLOCK_BLUE = (0.25, 0.35, 0.55, 1.0)
YELLOW, WHITE = (0.95, 0.75, 0.1, 1.0), (0.92, 0.92, 0.9, 1.0)

# truth for the free parameters, known parameters, duration (as in synthetic_e2e.py)
CASES = {
    "sliding_block": ({"friction": 0.55, "initial_velocity": 2.6}, {}, 2.0),
    "bouncing_ball": ({"restitution": 0.55, "drop_height": 1.0, "lateral_velocity": 0.5}, {"air_drag": 0.002}, 2.0),
    "pendulum": ({"length": 0.45, "damping": 0.15, "initial_angle": 1.3}, {"mass": 0.5, "frictionloss": 1e-5}, 4.0),
    "rolling_cylinder": ({"rolling_friction": 0.005, "initial_velocity": 1.4}, {}, 2.0),
}
PAINTS = {"sliding_block": [("plain blue", BLOCK_BLUE)], "bouncing_ball": [("yellow", YELLOW), ("white", WHITE)],
          "pendulum": [("yellow", YELLOW), ("white", WHITE)], "rolling_cylinder": [("plain blue", BLOCK_BLUE)]}
# the point a plain object is fitted at, when it is not the marker's place
PLAIN_TARGET = {"rolling_cylinder": "center"}
CURRICULUM = {"bouncing_ball": (0.4, 0.7, 1.0)}


def clip(scene, params, duration, paint, rng, target=None):
    frames, _, px = synthetic_video(
        scene, params, duration=duration, fps=FPS, width=W, height=H, marker_rgba=paint, target=target
    )
    frames = np.concatenate([np.repeat(frames[:1], REST, 0), frames])
    px = np.concatenate([np.repeat(px[:1], REST, 0), px])
    noisy = np.clip(frames + rng.normal(0, NOISE, frames.shape), 0, 255).astype(np.uint8)
    return noisy, px


def track(kind, frames, px, name):
    if kind == "marker":
        return track_marker(frames, FPS)
    if kind == "appearance":
        return track_object(frames, FPS, tuple(px[0]))
    point = tuple(px[0]) if name == "sliding_block" else None
    return track_moving(frames, FPS, point, keep_offset=point is not None)


def run(name, evals):
    scene = get_scene(name)
    truth, fixed, duration = CASES[name]
    rng = np.random.default_rng(0)
    variants = [("red marker", None, "marker")]
    for label, paint in PAINTS[name]:
        variants += [(label, paint, "appearance"), (label, paint, "background")]
    rows, errors = [], {}
    for label, paint, kind in variants:
        target = PLAIN_TARGET.get(name) if paint is not None else None
        frames, px = clip(scene, {**fixed, **truth}, duration, paint, rng, target)
        t0 = time.time()
        tr = track(kind, frames, px, name)
        secs = time.time() - t0
        err = np.linalg.norm(tr.raw - px, axis=1)
        errors[f"{label} / {kind}"] = err
        row = {"scene": name, "object": label, "tracker": kind, "found": float(tr.found.mean()),
               "err_mean": float(np.nanmean(err)), "err_max": float(np.nanmax(err)), "track_s": secs}
        motion = tr.slice(REST)
        if motion.found.mean() > 0.8:
            cal = calibrate_from_track(motion, FPS, scene, scene.default_camera, list(truth), fixed,
                                       image_size=(W, H), max_evals=evals, restarts=1, seed=0,
                                       curriculum=CURRICULUM.get(name), target=target)
            row["rel_err"] = {k: abs(cal.params[k] / v - 1) for k, v in truth.items()}
            row["rmse_px"] = cal.rmse_px
        rows.append(row)
        print(json.dumps(row))
    return rows, errors


def write(rows, path):
    lines = [
        "# Tracking without the red marker",
        "",
        "Rendered clips (320x240, 30 fps, 0.5 s at rest first, sensor noise sigma 2). Error = distance",
        "from the true projection of the point the simulator tracks (the plain can: its centre),",
        "over all frames. Fit = the scene's free parameters fitted to that track; the worst",
        "relative error among them.",
        "Command: `MUJOCO_GL=egl python experiments/plain_tracking.py`.",
        "",
        "| scene | object | tracker | found | error mean / max (px) | fit: worst param error | fit RMSE (px) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        fit = "no fit (lost)"
        rmse = ""
        if "rel_err" in r:
            k = max(r["rel_err"], key=r["rel_err"].get)
            fit = f"{100 * r['rel_err'][k]:.1f} % ({k})"
            rmse = f"{r['rmse_px']:.2f}"
        lines.append(f"| {r['scene']} | {r['object']} | {r['tracker']} | {100 * r['found']:.0f} % | "
                     f"{r['err_mean']:.2f} / {r['err_max']:.2f} | {fit} | {rmse} |")
    path.write_text("\n".join(lines) + "\n")


def plot(all_errors, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(all_errors), figsize=(4.2 * len(all_errors), 3.2), sharey=True)
    for ax, (name, errs) in zip(np.atleast_1d(axes), all_errors.items()):
        for label, e in errs.items():
            ax.plot(np.arange(len(e)) / FPS, e, label=label, lw=1)
        ax.set_title(name)
        ax.set_xlabel("time (s)")
        ax.set_ylim(0, 3)
    np.atleast_1d(axes)[0].set_ylabel("track error (px)")
    for ax in np.atleast_1d(axes):
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", type=int, default=600)
    ap.add_argument("--scenes", nargs="*", default=list(CASES))
    args = ap.parse_args()
    rows, errors = [], {}
    for name in args.scenes:
        r, e = run(name, args.evals)
        rows += r
        errors[name] = e
    out = ROOT / "docs" / "results"
    write(rows, out / "plain_tracking.md")
    plot(errors, out / "plain_tracking.png")


if __name__ == "__main__":
    main()
