"""Calibrate every clip of a recorded session and print a summary.

The session folder follows docs/capture_guide.md and holds a view.json (the saved
SceneView from the checkerboard clips). Each clip gets a fit.json.

With --joint, clips whose clip.json names the same "object" are fitted together:
one set of physics for the object, each clip with its own start.

With --heldout, every object with 3 or more clips has each clip predicted from
physics calibrated on its other clips (its start fitted on the first quarter only),
next to the scene's default physics. Each such clip gets a heldout.json.

Usage:  python experiments/fit_session.py data/real/<session> [--max-evals 1500] [--joint | --heldout]
"""

from __future__ import annotations

import argparse

from real2sim.pipeline import ObjectFit, heldout_session, run_session


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--max-evals", type=int, default=1500)
    ap.add_argument("--restarts", type=int, default=1)
    ap.add_argument("--joint", action="store_true", help="fit clips of the same object together")
    ap.add_argument("--heldout", action="store_true", help="predict each clip of an object from its others")
    args = ap.parse_args()
    if args.heldout:
        results = heldout_session(args.session, restarts=args.restarts)
        if not results:
            print("no object has 3 or more clips: nothing to hold out")
        for res in results:
            d = res.to_dict()
            phys = ", ".join(f"{k}={v:.4g}" for k, v in d["physics"].items())
            print(
                f"{res.clip.path.name:>14}  future rmse {d['rmse_future_px']:.2f} px"
                f" (default physics {d['default_rmse_future_px']:.2f} px)  from {'+'.join(d['calibrated_on'])}  {phys}"
            )
        return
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
