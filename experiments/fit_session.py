"""Calibrate every clip of a recorded session and print a summary.

The session folder follows docs/capture_guide.md and holds a view.json (the saved
SceneView from the checkerboard clips). Each clip gets a fit.json.

Usage:  python experiments/fit_session.py data/real/<session> [--max-evals 1500]
"""

from __future__ import annotations

import argparse

from real2sim.pipeline import run_session


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--max-evals", type=int, default=1500)
    ap.add_argument("--restarts", type=int, default=1)
    args = ap.parse_args()
    for res in run_session(args.session, max_evals=args.max_evals, restarts=args.restarts):
        d = res.to_dict()
        est = ", ".join(f"{k}={v:.4g}" for k, v in d["estimate"].items())
        flag = f"  (not identified: {', '.join(d['unidentified'])})" if d["unidentified"] else ""
        print(f"{res.clip.path.name:>14}  rmse {d['rmse_px']:.2f} px  release@{d['release_frame']}  {est}{flag}")


if __name__ == "__main__":
    main()
