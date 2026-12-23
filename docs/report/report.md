# real2sim: calibrating a physics simulator from a phone video

**Technical report, draft.** Karima Boussetta. Code: <https://github.com/kaarima/real2sim>

<!-- report.md is generated from template.md by `python experiments/tech_report.py`:
edit template.md. Every number comes from a report in docs/results. -->

## Abstract

A simulator is only as useful as its physics parameters, and the usual ways to measure
them (force sensors, motion capture) are not at hand for most people who train robot
policies. This report describes `real2sim`, a small, CPU-only pipeline that fits the
parameters of a MuJoCo scene (friction, rolling resistance, restitution, damping, servo
gains) to the motion of an object filmed with an ordinary phone on a tripod. The
pipeline calibrates the phone with a checkerboard, tracks one point of the object,
detects the release and fits the simulated motion to the track with CMA-ES. Every
algorithm is written from scratch in NumPy. On rendered videos with hidden parameters,
the identifiable parameters of four scenes come back within 0.24 %; a clip that
was not used for fitting is predicted within
0.0544–0.328 cm
of its true motion (default parameters:
14.3–30.7 cm);
and a policy learned in the calibrated simulator reaches its targets as well as one
learned with the true physics. The experiments also show where a video falls short:
it cannot weigh anything, it struggles to tell viscous from dry friction in a single
swing, and bounces make the fitting loss rugged unless the contact is simulated finely.
Real phone clips are the next step; this draft covers the synthetic study.

## 1. Introduction

Sim-to-real transfer has two broad answers to a simulator that doesn't match the world:
make the policy robust to many simulators (domain randomization [7, 8]), or make the
simulator match (system identification, and adapting the randomization to real data
[9, 10]). Both need some measurement of the real system. Here the measurement is the
cheapest one available: a phone video of the object moving on its own after a push, a
drop or a release.

The question this project asks is practical: **with a phone, a tripod, some tape and a
printed checkerboard, how well can a simulator be calibrated, and does the calibration
matter for a policy trained in it?** The contributions are:

1. a pipeline from a recorded clip to fitted parameters with uncertainty: camera
   calibration (Zhang's method [2]), three trackers (colour marker, background
   subtraction, a learned correlation filter [5]), release detection, joint fitting of
   several clips of one object, and a Laplace posterior with a sloppiness analysis that
   names the parameter combinations a video cannot see;
2. a synthetic benchmark of five scenes rendered with hidden parameters, so every step
   can be checked against the truth;
3. a set of findings about what limits calibration from video: unobservable mass
   scales, near-degenerate friction models, the effect of contact resolution on the
   loss landscape, and the cost of skipping camera calibration;
4. two robot-learning checks: one-action goal-reaching policies and a two-push
   feedback policy trained in default, randomized and calibrated simulators.

All code runs on a laptop CPU; core algorithms (CMA-ES, Levenberg-Marquardt,
calibration, trackers, losses) are implemented from scratch and the library versions
are used only as baselines in tests.

## 2. Method

![The five scenes](../media/scenes.gif)

*Figure 1: the five parameterized scenes. The red dot is the tracked point.*

### 2.1 Scenes

Five MuJoCo [1] scenes, each with a small set of named parameters, a box of plausible
values and a log scale for scale-like parameters:

| scene | motion | parameters |
|---|---|---|
| sliding block | pushed along the floor, slides to rest | mass, friction, initial velocity |
| bouncing ball | dropped with some sideways speed | mass, restitution, drop height, lateral velocity, air drag |
| rolling cylinder | launched rolling, slowed by rolling resistance | mass, rolling friction, initial velocity |
| pendulum | released from an angle | length, mass, hinge damping, dry friction, initial angle |
| 2-link arm | position servos follow a known sine command | link masses, joint damping, servo gain |

The ball needed special care (Section 4.3): it runs at a 1/2400 s timestep, every step
near or in contact is split into 16 sub-steps, and restitution is an exact parameter,
obtained by inverting the simulated restitution-versus-damping curve of MuJoCo's
one-sided contact.

### 2.2 Camera

The simulator renders through an ideal pinhole camera. A phone is not one: its
principal point is off centre and its lens has radial and tangential distortion. A
clip of a checkerboard moved in front of the phone gives the intrinsics and distortion
(Zhang's closed form [2] refined with Levenberg-Marquardt [4]); one frame of the board
standing upright in the plane of motion gives the camera's pose in the scene. Tracked
pixels are then undistorted and mapped into the simulator's ideal camera, so the fit
compares pixels with pixels. Without a board, two marks of known position in the plane
of motion (a ruler) give a coarser pose.

### 2.3 Tracking and release

Three trackers, picked per clip in its `clip.json`, all followed by a constant-velocity
Kalman filter [12]:

- **colour marker**: a piece of matte red tape; pixels within a colour range, centroid
  of the largest blob near the prediction;
- **background subtraction**, for plain objects without tape: the empty scene is the
  per-pixel median of frames sampled across the clip (taken from two half-clip medians,
  because an object that stops early *is* the median of the second half), a robust
  noise level, a shadow test (darker but same chromaticity), morphological opening and
  connected components; the centre is taken over the blob's thick core so a pendulum's
  string or a thin shadow doesn't pull it;
- **learned appearance** (MOSSE correlation filter [5]) for textured objects: the
  filter is trained in closed form in the Fourier domain from the first frame and
  updated online.

The release is the last frame before the tracked point starts to move, refined to a
fraction of a frame by fitting a time offset together with the physics.

### 2.4 Fitting

The loss is the mean squared pixel distance between the tracked and the simulated
point, over the frames where the track exists. Time-shift and dynamic-time-warping [11]
variants exist for clips whose timing is uncertain. Parameters live in a unit box
(log-uniform for scale parameters) so one step size suits masses and friction
coefficients alike.

The default optimizer is CMA-ES [3, 13] with weighted recombination, cumulative
step-size adaptation, rank-one and rank-μ covariance updates, box handling by
projection plus a quadratic penalty, and IPOP restarts [14]. Baselines are
Levenberg-Marquardt and Adam [15] on finite-difference derivatives. For bouncing
motion a horizon curriculum fits the first 40 %, then 70 %, then all of the track.

Several clips of the same object can be fitted jointly: the physics is shared, each clip
keeps its own initial conditions and release time.

### 2.5 Uncertainty and identifiability

Around the estimate, the Gauss-Newton Hessian 2JᵀJ/N (central-difference Jacobian of the
simulated track) gives a Laplace posterior, covariance σ²(JᵀJ)⁻¹ with σ the fit's
residual. Its eigen-decomposition is a sloppiness analysis [6]: directions with tiny
eigenvalues are parameter combinations the motion does not constrain, and the posterior
falls back to the prior along them. The posterior is also used to set domain
randomization ranges (Section 5).

## 3. Experimental setup

Every experiment is synthetic: a scene is simulated with hidden "true" parameters,
rendered at 320×240 and 30 fps (identifiability and optimizer studies use the 3D point
at 60 fps with 2 mm noise instead), and the pipeline sees only the frames. Each table
below is copied from a report in [`docs/results`](../results/README.md) written by the
script named in its caption; Section 7 lists the commands.

## 4. Results

### 4.1 What a video can identify

From a 3D track with 2 mm noise, CMA-ES fits all parameters of a scene at once
([identifiability report](../results/identifiability.md)). The global mass scale is
unobservable in every scene: the block and the cylinder decelerate independently of
their mass, the ball only feels its air drag divided by its mass, the pendulum only sees
damping and dry friction relative to its mass, and scaling all masses, joint damping and
servo gain of the arm by one factor leaves its motion unchanged. The smallest relative
Hessian eigenvalue is 2e-28 for the sliding block and 2e-8
for the pendulum. For the ball and the arm it is only 1e-4 and
1e-4, although doubling the ball's mass and drag, or all four arm
parameters, changes the simulated track by 5e-16 m: those directions are exactly flat,
and what remains is finite-difference noise from the contacts and the servos. A
threshold well above zero is needed to call a direction unidentified. Along these directions the Laplace interval falls back to the prior range and still
covers the truth. The practical rule: weigh one object, or measure one gain, and fix it.

![identifiability](../results/identifiability.png)

*Figure 2: recovered parameters and sloppiness spectra per scene (`experiments/identifiability.py`).*

### 4.2 Optimizers

With only the identifiable parameters free, the three optimizers get the same budget of
rollouts from four random starts ([optimizer report](../results/optimizers.md)):

| scene | CMA-ES success | LM (FD) success | Adam (FD) success | CMA-ES median loss ratio | LM (FD) median loss ratio | Adam (FD) median loss ratio |
|---|---|---|---|---|---|---|
| sliding_block | 4/4 | 4/4 | 2/4 | 0.979 | 0.985 | 134 |
| bouncing_ball | 4/4 | 3/4 | 3/4 | 0.988 | 0.99 | 2.63 |
| rolling_cylinder | 4/4 | 2/4 | 0/4 | 0.986 | 8.32 | 204 |
| pendulum | 3/4 | 4/4 | 0/4 | 1.02 | 0.997 | 26.7 |
| two_link_arm | 0/4 | 0/4 | 0/4 | 1.02 | 9.86 | 21.3 |

*Table 1: success = every parameter within 2 % of the truth; loss ratio = final loss over
the loss of the true parameters on the same noisy data (`experiments/optimizer_comparison.py`).*

Levenberg-Marquardt is the fastest on smooth motions (the sliding block, the
pendulum: about 10× fewer rollouts than CMA-ES to reach the noise floor) and unreliable
on the rolling cylinder and the sloppy arm; Adam on a finite-difference gradient is the
worst of both. CMA-ES stays the default, and Levenberg-Marquardt is a good final polish.
The contact sub-steps of Section 4.3 changed the ball from the hardest case to an easy
one: CMA-ES now recovers it from
4/4 starts and
Levenberg-Marquardt from
3/4, against
1/4 and 2/4 before.

### 4.3 End to end on rendered video

Render, track, calibrate ([synthetic end-to-end report](../results/synthetic_e2e.md)):

| scene | fitted | tracker error (max px) | fit RMSE (px) | worst parameter error | held-out clip: default / calibrated / true physics (cm) |
|---|---|---|---|---|---|
| sliding block | friction, initial_velocity | 0.26 | 0.09 | 0.02 % (friction) | 31 / 0.33 / 0.15 |
| bouncing ball | restitution, drop_height, lateral_velocity | 0.35 | 0.08 | 0.24 % (restitution) | 15 / 0.2 / 0.12 |
| rolling cylinder | rolling_friction, initial_velocity | 0.37 | 0.15 | 0.01 % (rolling_friction) | 21 / 0.47 / 0.33 |
| pendulum | length, damping, initial_angle | 0.30 | 0.08 | 0.11 % (damping) | 14 / 0.054 / 0.055 |
| 2-link arm | mass2, damping, kp | 0.57 | 0.24 | 5.2 % (mass2) | not run |

*Table 2: tracker error, fit RMSE and the worst parameter error per scene, and the
held-out prediction error of Section 4.5 (`experiments/benchmark.py`).*

Friction and rolling resistance come back within 0.02 % and
0.01 %, pendulum length and damping within
0.04 % and 0.11 %, restitution within
0.24 %. The arm, with one mass known, is
5.20 % off along its remaining near-symmetric direction, which its
posterior flags as poorly identified.

Restitution was the hard one. A bounce lasts about 7 ms, a handful of solver steps; at
1/600 s the bounce height depended on where the impact fell between two steps, with a
±10 % ripple in effective restitution, which showed up as hundreds of narrow local
minima. A finer timestep cut the ripple to ±2 % and the contact sub-steps to about
0.15 %; before the sub-steps restitution came back about 3 % off.

A bug worth reporting: after `mj_step`, MuJoCo's site positions still describe the state
*before* integration. Read as "the position at this frame", they put the tracked point
one physics step behind the rendered frame, a 2 px, speed-dependent tracker "error".
Calling `mj_kinematics` before reading positions fixes it.

### 4.4 Camera calibration

The phone is rolled by 3° and tracks get 0.3 px of noise
([calibration report](../results/calibration.md)):

| scene | camera model | fit RMSE [px] | parameter errors |
|---|---|---|---|
| sliding_block | ideal lens | 7.74 | friction 2.13 %, initial_velocity 2.08 % |
| sliding_block | ruler | 0.36 | friction 0.07 %, initial_velocity 0.06 % |
| sliding_block | board | 0.28 | friction 0.01 %, initial_velocity 0.01 % |
| pendulum | ideal lens | 7.23 | length 2.28 %, damping 5.95 %, initial_angle 2.69 % |
| pendulum | ruler | 0.60 | length 0.20 %, damping 0.30 %, initial_angle 0.28 % |
| pendulum | board | 0.29 | length 0.01 %, damping 0.17 %, initial_angle 0.06 % |

*Table 3: assuming an ideal lens, a ruler in the plane of motion, or a checkerboard
calibration (`experiments/camera_calibration.py`).*

The ideal-lens assumption costs 7.23 px
of fit RMSE on the pendulum and a few percent on every parameter; a ruler removes most
of it and a checkerboard brings it down to the noise. The from-scratch calibration
agrees with OpenCV's `calibrateCamera` to 1e-4 in the tests.

### 4.5 Predicting a clip that wasn't fitted

The real test of a calibration is a clip it didn't see. Each object gets three clips
started differently; the simulator is calibrated on clips A and B and predicts the unseen
75 % of clip C (its start is fitted on the first 25 %)
([held-out report](../results/heldout.md)):

| scene | default | single A | single B | joint A+B | true |
|---|---|---|---|---|---|
| sliding_block | 30.7 | 1.94 | 0.326 | 0.328 | 0.151 |
| rolling_cylinder | 21 | 0.531 | 0.361 | 0.475 | 0.334 |
| bouncing_ball | 15.1 | 0.126 | 0.306 | 0.205 | 0.124 |
| pendulum | 14.3 | 0.269 | 0.555 | 0.0544 | 0.055 |

*Table 4: world RMS error in cm (`experiments/heldout_validation.py`).*

Joint fitting matters most for the pendulum: one swing trades viscous damping for dry
friction (dry friction came back as
0.0001058 from swing A,
truth 0.01); two swings
with different amplitudes pin both, and the joint fit predicts clip C at
0.0544 cm, as well as the true
physics (0.055 cm).

### 4.6 Tracking without tape

With the marker repainted to the object's colour ([plain tracking report](../results/plain_tracking.md)),
background subtraction tracks a plain yellow ball within
0.09 / 0.27 px
(mean / max) and a pendulum bob within
0.16 / 0.43 px,
as well as the red marker; the learned appearance tracker loses these textureless
objects in most frames. Contrast is what matters: a white ball on a light grey floor
sits about a pixel high once it rolls. A plain block works with its first-frame point,
but perspective moves the offset between the blob centre and that point, so tape or a
textured box is better there. A plain rolling can has no rim point to follow, but the
middle of its silhouette is the projection of its centre (an affine view keeps the
cylinder's point symmetry): fitted as the can's centre, it is tracked within
0.36 / 0.47 px
and the fit is off by
0.3 % (rolling_friction). The centre does not see the can turn, so slipping goes unnoticed without a marker.

## 5. Using the calibrated simulator

**One action.** A policy picks a push speed for a slide distance, or a drop height for a
bounce height. It is learned purely from simulated tries (try random actions, regress
the action on what it achieved) in the default simulator, a widely randomized one, the
calibrated one, one randomized over the calibration's posterior, and the true physics,
then run in the synthetic "real" world ([policy transfer report](../results/policy_transfer.md)):

| task | default sim | calibrated sim | true physics |
|---|---|---|---|
| push a block to a distance | 22 cm | 0.6 cm | 0.016 cm |
| drop a ball to a bounce height | 9.7 cm | 0.1 cm | 0.056 cm |

*Table 5: mean miss in the "real" world (`experiments/policy_transfer.py`).*

Wide randomization is worse than none on the push task (a mean miss of
45 cm against
22 cm): the policy averages worlds that need very different pushes. Randomizing
over the calibration's posterior is as good as the point estimate.

**Feedback.** The block must end on a mark in two pushes; before the second, the
controller sees where the block stopped ([feedback report](../results/feedback_policy.md)):

| training sim | 1 push | 2 pushes | 2 + adapt | 2 + adapt + reserve | reserve |
|---|---|---|---|---|---|
| default | 34 / 0 % / 0 % | 25 / 0 % / 0 % | 3.7 / 36 % / 29 % | 2.6 / 53 % / 29 % | 11% |
| wide DR | 42 / 0 % / 0 % | 47 / 2 % / 20 % | 70 / 2 % / 18 % | 77 / 0 % / 31 % | 61% |
| calibrated | 4.1 / 31 % / 42 % | 2 / 62 % / 29 % | 2.6 / 53 % / 29 % | 0.65 / 98 % / 18 % | 11% |
| calibrated DR | 4.1 / 31 % / 40 % | 2 / 62 % / 29 % | 2.6 / 49 % / 29 % | 0.63 / 98 % / 18 % | 11% |
| true | 3.9 / 33 % / 33 % | 2 / 67 % / 27 % | 2.6 / 53 % / 29 % | 0.61 / 96 % / 16 % | 11% |

*Table 6: mean miss / within 2 cm / overshoot (`experiments/feedback_policy.py`).*

Feedback alone does not save a wrong simulator: each push covers only part of what the
default sim promises. Measuring that ratio on the first push (adapt) helps it, but adds
noise for a good simulator. What works is a reserve: stop the first push short by two
standard deviations of what the simulator is unsure about, so the last push is a short
correction. With calibration, feedback, adaptation and the reserve the mean miss is
0.65 cm, as good as the
true physics (0.61 cm). Wide randomization fails outright: its inverse policy, regressed over
worlds from ice to rubber, is not even monotone in the target distance.

## 6. Limitations and next steps

- **No real clips yet.** All results are on rendered video with an exact lens model, no
  motion blur, no rolling shutter and no stabilisation. The first real session is
  planned (Section 6.1).
- **Intervals model random noise only.** Systematic errors (marker shading, lens model,
  camera pose) bias the estimate without widening the Laplace interval. Before the
  contact sub-steps the rugged loss on bounces also made them overconfident (the ball's
  drop height was covered in 2 of 3 seeds); since then every ±2σ interval in the
  identifiability study covers the truth, but over only three seeds.
- **Contact models.** The ball and block use MuJoCo's soft contacts with one friction
  coefficient; a real book on a table may have stick-slip that this model can't show.
- **Mass.** A video cannot measure it; it must be weighed.

### 6.1 The first real session

Filmed following the [capture guide](../capture_guide.md) and checked on the spot with
`experiments/check_session.py`:

| clip | what | tracker |
|---|---|---|
| `calib_checkerboard.mp4` | checkerboard moved in front of the phone, 15–20 views | – |
| `board_in_plane.mp4` | board upright in the plane of motion, 2 s | – |
| `ruler.mp4` | ruler in the plane of motion, 2 s | – |
| 3 × `drop_*` | tennis ball dropped from different heights, 120 fps if possible | background |
| 3 × `pendulum_*` | keys or a small bottle on a string, different angles, ≥ 10 s | background |
| 3 × `slide_*` | a book pushed at different speeds | marker, or a point on a textured cover |

Each object then gets the held-out test of Section 4.5 (two clips fitted, the third
predicted), which is the number that will say whether the synthetic results hold.

## 7. Reproducing

All commands run from the repository root on a CPU (`MUJOCO_GL=egl` for rendering).

| result | command |
|---|---|
| identifiability (Section 4.1) | `python experiments/identifiability.py` |
| optimizers (Section 4.2) | `python experiments/optimizer_comparison.py` |
| end to end (Section 4.3) | `python experiments/synthetic_e2e.py` |
| camera calibration (Section 4.4) | `python experiments/camera_calibration.py` |
| held-out clips (Section 4.5) | `python experiments/heldout_validation.py` |
| plain tracking (Section 4.6) | `python experiments/plain_tracking.py` |
| policy transfer, feedback (Section 5) | `python experiments/policy_transfer.py`, `python experiments/feedback_policy.py` |
| benchmark table and project page | `python experiments/benchmark.py` |
| this report | `python experiments/tech_report.py` |

## References

1. E. Todorov, T. Erez, Y. Tassa. MuJoCo: A physics engine for model-based control. IROS 2012.
2. Z. Zhang. A flexible new technique for camera calibration. IEEE TPAMI 22(11), 2000.
3. N. Hansen. The CMA Evolution Strategy: A Tutorial. arXiv:1604.00772, 2016.
4. D. W. Marquardt. An algorithm for least-squares estimation of nonlinear parameters. SIAM J. Applied Mathematics 11(2), 1963.
5. D. S. Bolme, J. R. Beveridge, B. A. Draper, Y. M. Lui. Visual object tracking using adaptive correlation filters. CVPR 2010.
6. R. N. Gutenkunst, J. J. Waterfall, F. P. Casey, K. S. Brown, C. R. Myers, J. P. Sethna. Universally sloppy parameter sensitivities in systems biology models. PLoS Computational Biology 3(10), 2007.
7. J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, P. Abbeel. Domain randomization for transferring deep neural networks from simulation to the real world. IROS 2017.
8. X. B. Peng, M. Andrychowicz, W. Zaremba, P. Abbeel. Sim-to-real transfer of robotic control with dynamics randomization. ICRA 2018.
9. F. Ramos, R. C. Possas, D. Fox. BayesSim: adaptive domain randomization via probabilistic inference for robotics simulators. RSS 2019.
10. Y. Chebotar, A. Handa, V. Makoviychuk, M. Macklin, J. Issac, N. Ratliff, D. Fox. Closing the sim-to-real loop: Adapting simulation randomization with real world experience. ICRA 2019.
11. H. Sakoe, S. Chiba. Dynamic programming algorithm optimization for spoken word recognition. IEEE Trans. Acoustics, Speech, and Signal Processing 26(1), 1978.
12. R. E. Kalman. A new approach to linear filtering and prediction problems. J. Basic Engineering 82(1), 1960.
13. N. Hansen, A. Ostermeier. Completely derandomized self-adaptation in evolution strategies. Evolutionary Computation 9(2), 2001.
14. A. Auger, N. Hansen. A restart CMA evolution strategy with increasing population size. IEEE CEC 2005.
15. D. P. Kingma, J. Ba. Adam: A method for stochastic optimization. ICLR 2015.
