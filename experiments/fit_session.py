"""Calibrate every clip of a recorded session and print a summary.

The session folder follows docs/capture_guide.md and holds a view.json (the saved
SceneView from the checkerboard clips). Each clip gets a fit.json.

With --joint, clips whose clip.json names the same "object" are fitted together:
one set of physics for the object, each clip with its own start.

Usage:  python experiments/fit_session.py data/real/<session> [--max-evals 1500] [--joint]
"""

from __future__ import annotations

import argparse

from real2sim.pipeline import ObjectFit, run_session


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--max-evals", type=int, default=1500)
    ap.add_argument("--restarts", type=int, default=1)
    ap.add_argument("--joint", action="store_true", help="fit clips of the same object together")
    args = ap.parse_args()
    fit = {"restarts": args.restarts} if args.joint else {"max_evals": args.max_evals, "restarts": args.restarts}
    for res in run_session(args.session, joint=args.joint, **fit):
        if isinstance(res, ObjectFit):
            phys = ", ".join(f"{k}={v:.4g}" for k, v in res.physics.items())
            print(f"{res.name:>14}  {len(res.clips)} clips together  {phys}")
            for i, clip in enumerate(res.clips):
                print(f"{'':>16}{clip.path.name}: rmse {res.rmse_px(i):.2f} px  release@{res.release_frames[i]}")
            continue
        d = res.to_dict()
        est = ", ".join(f"{k}={v:.4g}" for k, v in d["estimate"].items())
        flag = f"  (not identified: {', '.join(d['unidentified'])})" if d["unidentified"] else ""
        print(f"{res.clip.path.name:>14}  rmse {d['rmse_px']:.2f} px  release@{d['release_frame']}  {est}{flag}")


if __name__ == "__main__":
    main()
