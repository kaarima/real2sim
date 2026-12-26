# Results so far (synthetic data)

All numbers come from scripts in `experiments/` and are reproducible on a laptop CPU.

| report | what it answers |
|---|---|
| [benchmark.md](benchmark.md) | all of the below in one table (built from the other reports) |
| [identifiability.md](identifiability.md) | from a clean-ish 3D track (2 mm noise), which parameters can be recovered at all? |
| [optimizers.md](optimizers.md) | CMA-ES vs. finite-difference Levenberg-Marquardt vs. finite-difference Adam at equal rollout budget |
| [synthetic_e2e.md](synthetic_e2e.md) | full pipeline on rendered videos: render → colour tracking → calibration |
| [calibration.md](calibration.md) | checkerboard camera calibration: how many views, and what skipping it costs |
| [heldout.md](heldout.md) | calibrate on two clips of an object, predict a third started differently |
| [policy_transfer.md](policy_transfer.md) | a policy trained in the default, randomized or calibrated sim, run in the "real" world |
| [feedback_policy.md](feedback_policy.md) | two pushes with feedback: does looking where the block stopped make up for a wrong simulator? |
| [plain_tracking.md](plain_tracking.md) | no red marker: background subtraction vs. the appearance tracker on plain balls, bobs, a block and a can |
| [incline_joint.md](incline_joint.md) | does a slide on a tilted board, next to a flat one, pin the friction better than a second flat slide? |

![identifiability](identifiability.png)

## Findings

1. **Kinematics can't weigh things.** In every scene a global mass scale is unobservable:
   the sliding block and rolling cylinder decelerate independently of mass, the pendulum only
   sees damping/mass and friction/mass, and for the servo-driven arm scaling *all* masses,
   joint damping and servo gain by the same factor leaves the motion bit-for-bit identical.
   The ball only feels its air drag divided by its mass. The Gauss-Newton Hessian finds
   these directions automatically (relative eigenvalues of 1e-8 to 1e-28 at the truth;
   1e-4 for the ball and the arm, whose directions are just as flat, 5e-16 m change in the
   track when doubled, but whose finite differences are noisier) and the Laplace posterior falls back to the prior range along
   them, so the ±2σ intervals still cover the truth. Practical consequence: weigh one object
   (or measure one gain) and fix it.
2. **Viscous vs. dry friction** on the pendulum is nearly degenerate over a 4 s swing:
   both just make the amplitude decay. Longer clips (until the pendulum stops) separate them,
   because dry friction stops the motion in finite time.
3. **Contacts make the loss rugged.** A bounce lasts ~7 ms, i.e. a handful of solver steps.
   At 1/600 s the bounce height depended on where the impact fell between two steps (±10 %
   restitution ripple), which shows up as hundreds of narrow local minima. Fixes applied:
   a finer timestep for the ball scene (ripple ±2 %), contact sub-steps on top of it (every
   step near or in contact is split in 16, so the bounce no longer jumps by 2 % when an
   impact crosses a step boundary; ripple ~0.15 %), an exact restitution parameter by
   inverting the simulated e(ζ) curve of MuJoCo's one-sided contact (a plain spring-damper
   formula is off by up to 0.1 because the contact can't pull), and a horizon curriculum
   (fit the first 40 % of the track, then 70 %, then all).
4. **Gradients are fast but fragile.** With finite differences, Levenberg-Marquardt reaches the
   noise floor in ~20–30 rollouts on smooth motions (pendulum, sliding block), roughly 10×
   faster than CMA-ES, but stalls on the rolling cylinder (2/4 starts) and the sloppy arm.
   Plain finite-difference Adam is the worst of both worlds. CMA-ES stays the default; LM
   is a good final polish. The ball used to be the hardest case for every optimizer (CMA-ES
   1/4 starts, LM 2/4); with the contact sub-steps its loss is smooth enough that CMA-ES
   recovers it from 4/4 starts and LM from 3/4 (rerun Dec 22).
5. **End-to-end on rendered video** (320×240, 30 fps): the NumPy colour tracker is within
   0.6 px of the true projection, fits reach 0.1–0.25 px RMSE, and friction, rolling
   resistance, pendulum length and damping come back within 0.4 %. Restitution came back
   within ~3 % before the contact sub-steps (several bounce sequences fit the 30 fps
   track equally well); with them, within 0.24 % (rerun Dec 21). The arm (with one
   mass known) is off by ~5 % along its remaining near-symmetric direction, which the
   posterior correctly flags as poorly identified.
6. **A subtle bug worth sharing:** after `mj_step`, MuJoCo's `site_xpos` still describes the
   state *before* integration. Sampling it as "the position at this frame" puts the tracked
   point one physics step behind the rendered frame, which showed up as a 2 px,
   speed-proportional tracker "error". Call `mj_kinematics` (or `mj_forward`) before
   reading positions.

7. **Calibrate the camera, or at least put a ruler in the shot.** Assuming an ideal lens
   (a phone's nominal field of view, no distortion, centred principal point) biases
   friction, pendulum length and damping by 2–6 % even with the true camera pose, and the
   fit RMSE jumps to 5–8 px. Two marks of known position in the plane of motion (a ruler)
   remove most of it (0.1–0.3 %); a checkerboard calibration brings it down to the noise
   level. The calibration is written from scratch (Zhang's method + Levenberg-Marquardt)
   and agrees with `cv2.calibrateCamera` to 1e-4.

8. **The real test is a clip you didn't fit.** Calibrated on two clips and asked to predict
   a third (its start fitted on the first 25 %, the rest predicted), the simulator is off by
   0.05–0.5 cm on the block, cylinder and pendulum, against 14–31 cm with default
   parameters. Two pendulum swings fitted jointly (shared physics, own release angle and
   release time each) predict 5× better than either swing alone: a single swing trades
   viscous for dry friction (frictionloss came back as 0.0001 from the big swing, truth
   0.01), two amplitudes pin both. Bounces were the weak spot (3–5 cm on the held-out ball)
   until the contact sub-steps: the problem was the simulator, not the fit. Now the ball
   is predicted within 0.1–0.3 cm, about as well as with the true physics (0.12 cm), with
   restitution within 0.3 % and air drag within 6 %.
   Fitting more parameters needs a bigger budget: CMA-ES stopped at 800 evaluations on a
   7-parameter joint fit sat at 1.8× the noise floor, so the budget now scales per
   parameter.

9. **Calibration is what makes a policy transfer.** A one-action policy (push speed for a
   slide distance, drop height for a bounce height) learned from simulated tries in the
   default sim misses by 22 cm (push) and 9 cm (bounce) in the "real" world; learned in
   the sim calibrated from one noisy clip it misses by 0.6 cm and 0.1 cm, close to what
   the true physics allows (the bounce was 1.1 cm before the contact sub-steps). Randomizing over the whole parameter range is worse than not
   randomizing on the push task (45 cm): the policy averages worlds that need very
   different pushes. Randomizing over the calibration's posterior is as good as the point
   estimate when the posterior is sound. Before the contact sub-steps one clip left the
   ball's air drag unidentified and the range fell back to the prior (2.5 cm); now both
   ball parameters are pinned and calibrated DR misses by 0.17 cm against 0.1 cm for the
   point estimate.

10. **Feedback helps a wrong simulator only if it learns from what it sees.** Pushing a
   block onto a mark in two pushes (look where it stopped, push the rest) cuts the default
   sim's miss from 34 to 25 cm: every push still covers only ~55 % of what the sim
   promises. Measuring that ratio on the first push and planning the second with it
   (adapt) brings the default sim to 2.6–3.7 cm. But adapting on one noisy push also adds
   noise: with a calibrated sim, adapt alone is *worse* than plain feedback (2.6 vs 2 cm,
   3 % speed noise). What makes it work is a reserve: the first push stops short by 2 sigma
   of what the sim is unsure about, so the last push is a short, precise correction.
   Calibrated sim + feedback + adapt + reserve: 0.65 cm mean, 98 % of marks within 2 cm,
   as good as the true physics, against 4 cm open loop. The default sim gets a reserve
   that is too small (it believes its friction), so its first push still learns the right
   ratio but from a noisy single push: 2.6 cm. Wide domain randomization fails outright:
   its inverse policy, regressed over worlds from ice to rubber, is not even monotone in
   the target distance, and no feedback rescues a policy that asks for a harder push to
   go less far.

11. **A plain ball needs no tape, only a tripod.** Subtracting the empty scene (learned
   from the clip itself) tracks a plain yellow ball within 0.09 px and a pendulum bob
   within 0.16 px, as well as the red marker (0.11 px), with the bob's rod and the ball's
   shadow in view; restitution and damping come out within 0.1–0.2 %. Contrast is what
   matters: a white ball on the light grey floor loses its shaded underside and sits
   ~1 px high once it rolls on the floor (restitution 0.8 % off). The learned appearance
   tracker loses all of these plain objects (15–32 % of frames found): it needs texture.
   A plain block works with its first-frame point and the offset kept, but perspective
   moves that offset by up to 2.5 px (friction 1.3 % off): tape or a textured box is
   better there. A plain can is fine without tape: the middle of its silhouette is the
   projection of the can's centre (an affine view keeps a cylinder's point symmetry), so
   with `"target": "center"` it is tracked within 0.36 px (0.47 max) and rolling
   resistance comes back 0.3 % off (red rim marker: 0.0 %). Against the middle of the
   end cap facing the camera the same track is 2.4 px off. The centre can't see the can
   turn: in MuJoCo's soft contact the simulated can turns ~6 % slower than it rolls at
   high rolling resistance, which the marker sees and the centre doesn't. Two details made it work: the empty scene comes from two half-clip
   medians, because an object that stops early and sits still for the rest of the clip
   *is* the plain median there; and the centre is taken over the blob's thick core with
   edge pixels weighted by contrast, which drops the string and stops the centre from
   jumping by a pixel row when noise flips one pixel (rest jitter 0.4 → 0.2 px, which
   had moved the detected release by three frames).

12. **A tilted board doesn't pin friction better, and its angle has to be right.** Fitted
   jointly with a flat slide, a second slide on a 6° board gives the same friction error as
   a second flat one (0.41 % downhill, 0.09 % uphill, 0.45 % flat; median of 5 seeds, all
   within 1.2 %). Downhill the block slides longer, but the interval only narrows from
   0.39 % to 0.36 %; uphill it stops sooner and widens to 0.66 %. An angle read 0.5° too
   steep costs +2.9 %, nearly the +3.0 % a tilted slide alone would give
   (mu' cos t' − sin t' = mu cos t − sin t): the flat clip hardly pulls it back, and the
   Laplace interval (0.53 %) doesn't see it. So use a board only when the table is too
   short or the object needs a slope to move, and measure its angle to 0.1–0.2°.
   Also: at 150 evaluations per parameter the 5-parameter joint fit stopped up to 6 % off
   with a 0.6 % interval; it needs ~600.

13. **A joint fit needs about 600 evaluations per parameter.** Fitting one block's friction
   from 2, 3 and 4 slides (5, 7 and 9 parameters, 5 seeds), 150 per parameter is far too
   few (loss up to 17× the converged one, friction up to 19 % off). At 300 the friction is
   already within 1.7 %, but at 9 parameters one run's loss stays 11 % above converged, so
   the clips' own launch speeds are not settled yet. 600 and 1000 reach the same loss on
   every seed, so `run_object` now defaults to 600 (`docs/results/joint_budget.md`).

## Limitations

- The Laplace intervals model random tracking noise only. Systematic errors (marker shading,
  lens distortion, wrong camera pose) bias the estimate without widening the interval. On
  bounces the rugged loss made the intervals overconfident before the contact sub-steps
  (drop height covered in 2 of 3 seeds); rechecked Dec 22, every interval of the
  identifiability study covers the truth (3 seeds), and the ball's restitution comes back
  within 0.2 % (was 1.3 %).
- Camera calibration is tested on rendered checkerboards only (exact lens model, no motion
  blur, perfectly flat board). Real phones also have rolling shutter and video
  stabilisation, which the model does not cover; turn stabilisation off when filming.
