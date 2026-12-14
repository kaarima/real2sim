# Progress

Newest entry first. Each entry: what was done, decisions, what's next.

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
