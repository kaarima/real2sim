# Roadmap

Work top to bottom. Each item ends with code that runs and tests that pass. CPU only.

## M1 – Synthetic ground truth
- [x] Project skeleton, CI
- [x] Parameterized scenes: sliding block, falling/bouncing ball, rolling cylinder, pendulum, 2-link arm
- [x] Synthetic video renderer (offscreen MuJoCo) with known parameters + camera model
- [x] Trajectory loss functions (position, velocity, DTW for timing mismatch)

## M2 – Optimizers (from scratch)
- [x] CMA-ES implementation + unit tests on standard functions
- [x] Recover known parameters from synthetic trajectories (identifiability report per scene)
- [x] Finite-difference / MJX-style gradient baseline; compare convergence vs. CMA-ES
- [x] Uncertainty estimate on recovered parameters

## M3 – Video → trajectory
- [x] Simple colour/marker tracker (OpenCV) for controlled videos
- [x] Camera calibration from a checkerboard / known object size
- [ ] Learned keypoint or pose tracker option
- [x] Synthetic-video end-to-end test: render → track → identify → compare to ground truth

## M4 – Real videos
- [x] Data format + capture guide for phone videos
- [ ] Real experiments: sliding, falling, rolling objects; a robot arm
- [ ] Held-out validation (predict a new motion with identified params): synthetic done
  (`real2sim.heldout`, `forecast_clip`, all four motion scenes ~1 px), real clips pending
- [x] Joint fit of several takes (shared physics, per-take launch): `real2sim.joint`, `run_takes`

## M5 – Robot learning use
- [ ] Train a simple policy in the calibrated vs. uncalibrated sim, compare transfer
- [ ] Domain-randomization ranges derived from parameter uncertainty

## M6 – Release
- [ ] Side-by-side GIFs, benchmark table, project page
- [ ] Technical report
