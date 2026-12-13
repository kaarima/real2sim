# Roadmap

Work top to bottom. Each item ends with code that runs and tests that pass. CPU only.

## M1 – Synthetic ground truth
- [x] Project skeleton, CI
- [ ] Parameterized scenes: sliding block, falling/bouncing ball, rolling cylinder, pendulum, 2-link arm
- [ ] Synthetic video renderer (offscreen MuJoCo) with known parameters + camera model
- [ ] Trajectory loss functions (position, velocity, DTW for timing mismatch)

## M2 – Optimizers (from scratch)
- [ ] CMA-ES implementation + unit tests on standard functions
- [ ] Recover known parameters from synthetic trajectories (identifiability report per scene)
- [ ] Finite-difference / MJX-style gradient baseline; compare convergence vs. CMA-ES
- [ ] Uncertainty estimate on recovered parameters

## M3 – Video → trajectory
- [ ] Simple colour/marker tracker (OpenCV) for controlled videos
- [ ] Camera calibration from a checkerboard / known object size
- [ ] Learned keypoint or pose tracker option
- [ ] Synthetic-video end-to-end test: render → track → identify → compare to ground truth

## M4 – Real videos
- [ ] Data format + capture guide for phone videos
- [ ] Real experiments: sliding, falling, rolling objects; a robot arm
- [ ] Held-out validation (predict a new motion with identified params)

## M5 – Robot learning use
- [ ] Train a simple policy in the calibrated vs. uncalibrated sim, compare transfer
- [ ] Domain-randomization ranges derived from parameter uncertainty

## M6 – Release
- [ ] Side-by-side GIFs, benchmark table, project page
- [ ] Technical report
