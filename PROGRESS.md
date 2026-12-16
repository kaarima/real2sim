# Progress

Newest entry first. Each entry: what was done, decisions, what's next.

## 2026-12-16
Done
- M4: `pipeline.run_object` fits a session's clips of one object together (one set of
  physics, each clip its own start and `time_offset`); `run_session(joint=True)` groups
  clips by a new `object` field in `clip.json`, `fit_session.py --joint`. Each scene now
  lists its `start` parameters (push speed, drop height, release angle); `scene.physics()`
  is the rest.
- M5: `real2sim.randomize.Randomization`: domain-randomization ranges and samples from a
  fit's posterior (Gaussian in log/natural coordinates, correlations kept, truncated to
  2 sigma and to the parameter range, optional inflate and relative floor), plus the
  uninformed `prior` box.
- M5: `real2sim.policy`: two one-action goal tasks (push a block to a distance, drop a
  ball to a first-bounce height) and a policy learned from simulated tries (regress the
  action on what it achieved). Experiment `docs/results/policy_transfer.md`, 3 seeds,
  real world = hidden physics seen once through a noisy 30/60 fps track:
  push: default sim 22 cm off, calibrated 0.6 cm (100 % of targets within 2 cm);
  bounce: default 9.3 cm, calibrated 1.1 cm (80 %), true physics 0.9 cm (98 %).
- Fix: `laplace` called a friction known to 1 % "unidentified" whenever the fit had a
  `time_offset` free, because the offset (in seconds) dominated the eigenvalues. A clip's
  start and time offset are now profiled out (Schur complement) before the relative
  eigenvalue test. With two pendulum swings, damping now gets a real interval.

Decisions
- First try was to judge identifiability against the noise in the unit box. Rejected:
  it called the arm's exact mass/damping/gain scaling identified (finite differences
  leave that direction a small non-zero eigenvalue) and the intervals then covered the
  truth 0 % of the time. Kept the relative cut, with the start taken out first; the
  identifiability report keeps the same flags.
- Domain randomization samples the posterior Gaussian, not a box: when a video only
  pins a combination (damping vs. dry friction), samples follow that combination.
- Policy learning by regression on simulated tries (goal-conditioned supervised
  learning): cheap, no reward shaping, and the policy only knows the physics through
  the simulator it was trained in, which is exactly what we want to compare.

Findings worth a look
- Wide domain randomization (friction anywhere in 0.05–1) is *worse* than the default
  sim on the push task (45 cm): averaged over worlds that need very different pushes,
  the policy fits none of them. Randomizing is not a free substitute for measuring.
- Calibrated DR is no better than the calibrated point on these tasks. On the ball it is
  worse (2.5 cm vs 1.1 cm): for 2 of 3 seeds the single clip could not pin air drag, the
  posterior fell back to its whole range, and the randomized sim became nearly as vague
  as the uninformed one. When the ball's posterior does pin both, it is overconfident
  (seed 1: the truth is outside the 2-sigma ranges), as the Laplace caveat says.

Next
- M4: first real session (video list in the 2026-12-14 entry), fitted with `--joint`
  (give clips of one object the same `object` name in `clip.json`).
- Ball: two clips jointly for air drag, and judge identifiability per parameter against
  its prior width (frictionloss is still flagged next to a very well measured pendulum
  length).
- M5: a policy with feedback (several actions), and the same transfer test on real
  objects once the session exists.
- Test suite now takes ~70 s (> 1 min target): the joint-fit test is the slowest (20 s).

## 2026-12-15
Done
- M4: `JointProblem` (`real2sim.identify`): several clips of one object fitted together,
  physics shared, each clip's start (launch speed, release angle, `time_offset`) its own,
  named `name[i]`. Same interface as `Problem`, so CMA-ES, the curriculum, sloppiness and
  the Laplace posterior work on it unchanged.
- M4: `real2sim.validate.predict_heldout`: fit a new clip's start on its first 25 % with the
  physics fixed, predict the rest. Experiment `docs/results/heldout.md`: calibrated sims
  predict the unseen 75 % to 0.05–0.5 cm (block, cylinder, pendulum) vs. 14–31 cm with
  default parameters; joint fit of two pendulum swings is 5× better than one swing; the
  bouncing ball stays at 3–5 cm (1 cm with the true physics).
- M4: `pipeline.run_clip` / `run_session` for recorded clip folders: track the whole video,
  detect the release, fit with `time_offset` free, write `fit.json`. `SceneView.save/load`
  (`view.json` per session), `experiments/fit_session.py`, capture guide updated.
  `clip.json`'s `start_frame` now defaults to null (detect it).

Decisions
- Per-clip parameters are named `name[i]`; `time_offset[i]` is dropped from
  `Identification.params` like `time_offset`.
- Held-out clips get their own start fitted on a warmup (25 %): a new clip's launch speed or
  release angle is new information, only the physics should carry over.
- CMA-ES budget per fit = 300 evaluations × number of free parameters (800 flat left a
  7-parameter joint fit at 1.8× the noise floor).
- `time_offset` is always free for recorded clips: on a drawn test clip, 0.4 frame of
  release mismatch biased friction by more than 5 %.
- The Laplace posterior's relative eigenvalue cut (`rcond`) flags pendulum frictionloss as
  unidentified even when two swings recover it to a few %, because the release angle's
  direction dominates the spectrum. Left as is for now (noted for a later fix: judge
  identifiability against the prior width per parameter).

Next
- M4: record the first real session (video list in the 2026-12-14 entry), save `view.json`, run
  `experiments/fit_session.py`, then held-out validation on the third clip of each motion.
- M4: joint fit across a session's clips of the same object (`run_session` fits each clip
  alone today).
- M5: domain-randomization ranges from the posterior, and a first policy trained in the
  calibrated vs. default sim (both doable on synthetic clips before real data exists).
- Ball: why held-out bounces drift (air drag vs. timing), maybe fit with the velocity loss.

## 2026-12-14
Done
- M3: camera calibration from scratch (`real2sim.calib`): normalised DLT homographies, Zhang's
  closed-form intrinsics, pose from homography, (k1, k2, p1, p2) distortion, Levenberg-Marquardt
  with a block-sparse finite-difference Jacobian and 1-sigma errors. Matches `cv2.calibrateCamera`
  to 1e-4 on the same corners. Checkerboard corners are detected with OpenCV; a NumPy
  checkerboard renderer (distorted camera, supersampled) makes test images without OpenGL.
- `SceneView`: maps phone pixels (distortion, off-centre principal point, roll) exactly into the
  simulator's ideal `CameraSpec`. Built from one upright board in the plane of motion
  (`view_from_board`) or, without a board, from two ruler marks + the phone's field of view
  (`view_from_ruler`). Pipeline: `calibrate_from_track`, and both entry points accept a SceneView.
- Experiment `docs/results/calibration.md`: ignoring the lens biases friction / pendulum length /
  damping by 2–6 % (fit RMSE 5–8 px); a ruler gets it to ~0.2 %; the board to the noise level.
- Time alignment: optional `time_offset` free parameter (sub-frame, interpolated sim) and
  `tracking.detect_motion_start` for clips that begin at rest. Half a frame of misalignment at
  30 fps biased the fitted launch speed by > 1 %; with the offset free it is back to < 0.3 %.
- Capture guide: how to film the calibration clip and the upright board, code to run them.

Decisions
- Corner detection stays with OpenCV (an input step, like video decoding); all geometry after it
  is ours. Corners are reordered so the first one is the image's top-left (OpenCV can return a
  board 180° flipped, which would put the camera on the wrong side in `view_from_board`).
- Keep `CameraSpec` simple (no roll, no distortion): instead of extending the simulator's camera,
  map the tracked pixels into it. Same camera centre, so the mapping is exact.
- Pixel conventions: calibration uses OpenCV's (centres at integers), tracker and sim use +0.5;
  `SceneView` converts.
- `time_offset` is the sim time of the first observed frame (negative when the clip starts
  before the release); it is dropped from `Identification.params` so they stay valid scene params.

Next
- M4: held-out validation on synthetic data (fit on one launch speed, predict another), then the
  same on the first real clips.
- M4: record the first real session (see list below) and run calibration → tracking → fit.
- Wire `detect_motion_start` + `time_offset` + `SceneView` into a `run_clip(folder)` for real clips.

Videos to record (first real session, see `docs/capture_guide.md`)
- `calib_checkerboard.mp4` (~20 s, board moved slowly), `board_in_plane.mp4` (2 s, upright board,
  measure its top-left inner corner), `ruler.mp4` (2 s)
- 3 × `slide_*` (pushed book or block), 3 × `drop_*` (tennis or ping-pong ball, 120 fps if possible),
  3 × `pendulum_*` (keys on a string, ≥ 10 s). Each clip starts with ~1 s at rest.

## 2026-12-13 (evening)
Done
- M1: five parameterized scenes behind one `Scene` API (sliding block, bouncing ball, rolling
  cylinder, pendulum, servo-driven 2-link arm), offscreen renderer with an explicit pinhole
  camera model (projection verified against rendered marker centroids), trajectory losses
  (position, velocity, time-shift, DTW from scratch).
- M2: CMA-ES from scratch (box constraints, tested on sphere/Rosenbrock/ellipsoid/Rastrigin),
  parameter identification with IPOP restarts and a horizon curriculum, Gauss-Newton
  sloppiness analysis, Laplace posterior with null-direction detection, FD Levenberg-Marquardt
  and FD Adam baselines. Reports: `docs/results/identifiability.md`, `docs/results/optimizers.md`.
- M3: NumPy colour tracker (HSV threshold, gating, constant-velocity Kalman filter) and a
  synthetic end-to-end benchmark (`docs/results/synthetic_e2e.md`, GIFs in `docs/media/`).
- M4: clip metadata format (`real2sim.data`) and `docs/capture_guide.md`.

Decisions
- Optimise in a normalised [0,1]^k box, log-uniform for scale parameters.
- Ball restitution: invert the simulated e(zeta) curve of the one-sided contact instead of the
  spring-damper formula; ball timestep 1/2400 s to remove impact-phase ripple.
- Finite-difference step 1e-2 of the parameter range for Jacobians: smaller steps see contact
  solver roughness, not the trend.
- Physics rollouts compile texture-free models (6x faster); rendering uses the full visuals.
- `mj_kinematics` before sampling the tracked site (it was one step stale after `mj_step`).
- Findings summarised in `docs/results/README.md` (mass scale is never observable from video).

Next
- M3: camera calibration (checkerboard, Zhang's method from scratch) and metric scale from a
  ruler; time alignment for clips whose start is not exactly the release.
- M4: run the pipeline on the first real phone clips once recorded (see capture guide).
- M4: held-out validation on synthetic data meanwhile (fit on one launch speed, predict another).

## 2026-12-13
- Project skeleton: package layout, first parameterized scene (sliding block), tests, CI.
- Next: remaining M1 scenes and the offscreen synthetic video renderer.
