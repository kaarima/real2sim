# Results so far (synthetic data)

All numbers come from scripts in `experiments/` and are reproducible on a laptop CPU.

| report | what it answers |
|---|---|
| [identifiability.md](identifiability.md) | from a clean-ish 3D track (2 mm noise), which parameters can be recovered at all? |
| [optimizers.md](optimizers.md) | CMA-ES vs. finite-difference Levenberg-Marquardt vs. finite-difference Adam at equal rollout budget |
| [synthetic_e2e.md](synthetic_e2e.md) | full pipeline on rendered videos: render → colour tracking → calibration |
| [calibration.md](calibration.md) | checkerboard camera calibration: how many views, and what skipping it costs |
| [heldout.md](heldout.md) | do parameters fitted on one clip predict a new launch of the same object? |
| [joint_fit.md](joint_fit.md) | what does fitting two takes together (shared physics, a launch each) buy over one take? |

![identifiability](identifiability.png)

## Findings

1. **Kinematics can't weigh things.** In every scene a global mass scale is unobservable:
   the sliding block and rolling cylinder decelerate independently of mass, the pendulum only
   sees damping/mass and friction/mass, and for the servo-driven arm scaling *all* masses,
   joint damping and servo gain by the same factor leaves the motion bit-for-bit identical.
   The Gauss-Newton Hessian finds these directions automatically (relative eigenvalues of
   1e-8 to 1e-28 at the truth) and the Laplace posterior falls back to the prior range along
   them, so the ±2σ intervals still cover the truth. Practical consequence: weigh one object
   (or measure one gain) and fix it.
2. **Viscous vs. dry friction** on the pendulum is nearly degenerate over a 4 s swing:
   both just make the amplitude decay. Longer clips (until the pendulum stops) separate them,
   because dry friction stops the motion in finite time.
3. **Contacts make the loss rugged.** A bounce lasts ~7 ms, i.e. a handful of solver steps.
   At 1/600 s the bounce height depended on where the impact fell between two steps (±10 %
   restitution ripple), which shows up as hundreds of narrow local minima. Fixes applied:
   a finer timestep for the ball scene (ripple ±2 %), an exact restitution parameter by
   inverting the simulated e(ζ) curve of MuJoCo's one-sided contact (a plain spring-damper
   formula is off by up to 0.1 because the contact can't pull), and a horizon curriculum
   (fit the first 40 % of the track, then 70 %, then all).
4. **Gradients are fast but fragile.** With finite differences, Levenberg-Marquardt reaches the
   noise floor in ~20–30 rollouts on smooth motions (pendulum, sliding block), roughly 10×
   faster than CMA-ES, but stalls on contact-rich (rolling cylinder, ball) and sloppy
   (arm) problems. Plain finite-difference Adam is the worst of both worlds. CMA-ES stays the
   default; LM is a good final polish.
5. **End-to-end on rendered video** (320×240, 30 fps): the NumPy colour tracker is within
   0.6 px of the true projection, fits reach 0.1–0.25 px RMSE, and friction, rolling
   resistance, pendulum length and damping come back within 0.4 %. Restitution comes back
   within ~3 %: several bounce sequences fit the 30 fps track equally well. The arm (with one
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

8. **Held-out forecasts are the real score.** Fit one clip, then predict a new launch of
   the same object (its launch estimated from the first quarter, physics frozen). For the
   sliding block, rolling cylinder and pendulum the identified physics predicts within
   0.7–1.6 px, about the same as the true physics, while the default physics is 5–167 px
   off. A parameter can be wrong and harmless: the pendulum's dry friction comes back
   ~10 % off along a sloppy direction and the forecasts don't notice. The ball now
   transfers too (0.9–1.0 px vs. 0.9 px with the true physics), after finding 9.

9. **Check the simulator before blaming the optimizer.** At 1/2400 s the ball's effective
   restitution was still a sawtooth in the impact phase: rising linearly while the first
   contact step moved later inside a step, then dropping by 2.2 % when the impact crossed
   into the previous step. Changing restitution by 0.05 % or the drop height by a mm could
   cross a step, so the loss had wells every ~0.002 of restitution, and CMA-ES stopped ~1 %
   off with a 4x-noise fit that did not transfer (6–15 px held-out). Splitting only the
   steps near or in contact into 16 (`BouncingBall.contact_substeps`; flight keeps the coarse
   step, rollouts ~2x slower) shrank the sawtooth to 0.15 %; one clip then fits at the noise
   level with restitution within ~0.1 %. In one try before the fix, a joint fit of two
   clips landed in another wrong well (restitution 0.818): the loss had to become smooth first.
   Reports made before this fix (identifiability, optimizers, synthetic end-to-end) still
   show the older ball numbers.

10. **A second take pins sloppy directions.** Fitting two release angles of the pendulum
   together cuts the dry-friction error from ~20 % to ~4 % and the damping error 4x: their
   share of the energy loss depends on amplitude, so only the true pair explains both.
   Held-out error barely changes, because forecasts don't depend on that direction.

## Limitations

- The Laplace intervals model random tracking noise only. Systematic errors (marker shading,
  lens distortion, wrong camera pose) bias the estimate without widening the interval, and on
  bounces the rugged loss made the intervals overconfident (not rechecked since the ball is
  sub-stepped).
- Camera calibration is tested on rendered checkerboards only (exact lens model, no motion
  blur, perfectly flat board). Real phones also have rolling shutter and video
  stabilisation, which the model does not cover; turn stabilisation off when filming.
