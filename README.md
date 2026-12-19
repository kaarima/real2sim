# real2sim

film a thing with your phone. the sim pretends it was there.

you record an object or robot moving, and `real2sim` tweaks a MuJoCo model (mass, friction, damping, bounciness,
motor gains) until the sim moves like the video. no fancy motion capture lab, just a phone and some patience.

![scenes](docs/media/scenes.gif)

*the five parameterized scenes: sliding block, bouncing ball, rolling cylinder, pendulum, 2-link arm. the red dot is
what gets tracked.*

## how

0. **calibrate the phone**: a printed checkerboard tells us the lens and where the phone stands; tracked pixels
   are then mapped into the sim's ideal camera (Zhang's method from scratch, `real2sim.calib`)
1. **track**: get the motion out of the video (colour marker + Kalman filter, `real2sim.tracking`)
2. **simulate**: run the MuJoCo scene with some guessed parameters (`real2sim.scenes`)
3. **compare**: how far off is the sim from the video (position / velocity / time-shift / DTW losses, `real2sim.losses`)
4. **optimize**: fix the guesses. CMA-ES written from scratch (`real2sim.cmaes`), plus finite-difference
   Levenberg-Marquardt and Adam baselines (`real2sim.gradient`)
5. **check**: how sure are we? Laplace posterior + "sloppiness" analysis that finds parameter combinations a video
   can't tell apart (`real2sim.identify`)

## does it work? (synthetic videos so far)

render a video with hidden parameters → track the red marker → calibrate. left: the "video" with the track,
middle: sim with default parameters, right: sim after calibration.

![ball](docs/media/e2e_bouncing_ball.gif)
![arm](docs/media/e2e_two_link_arm.gif)

- friction, rolling resistance, pendulum length/damping: recovered within 0.1–0.4 % from a 320×240 video
- restitution: ~3 % in the end-to-end table, which predates the sub-stepped ball; on the 640×480 held-out
  clips it now comes back within ~0.1 % (see below)
- skip the camera calibration and friction / pendulum length come out 2–6 % off; a ruler in the shot gets
  that down to ~0.2 %, a checkerboard to the noise level ([calibration report](docs/results/calibration.md))
- fit one clip, predict a new launch: friction, rolling resistance, the pendulum and the ball forecast new
  launches about as well as the true physics (~1 px) ([held-out report](docs/results/heldout.md))
- fit two takes together (shared physics, a launch each): pins combinations one take can only trade off
  ([joint fit report](docs/results/joint_fit.md))
- [synthetic end-to-end table](docs/results/synthetic_e2e.md) · [identifiability report](docs/results/identifiability.md) ·
  [optimizer comparison](docs/results/optimizers.md) · [what we learned](docs/results/README.md)

things worth knowing before filming anything:

- **a video can't weigh things.** scale every mass, damping and motor gain of the arm by the same factor and the
  motion is *exactly* the same. the sloppiness analysis finds this automatically. weigh one object and the
  problem goes away.
- **bounces are nasty to fit.** a tiny change in bounciness moves the third bounce by a whole frame, so the loss has
  many narrow valleys. fitting the first bounce first (a horizon curriculum) helps. and check the simulator
  first: with one physics step per 1/2400 s, the bounce jumped by 2 % whenever an impact crossed a step, which
  made those valleys. smaller steps only around the impact fixed it.
- **gradients are fast but fragile.** Levenberg-Marquardt needs ~10× fewer simulations than CMA-ES on smooth
  motions and gets stuck on contact-rich or sloppy ones. CMA-ES is the default.

## filming your own

see the [capture guide](docs/capture_guide.md): tripod, red tape, checkerboard, three takes of each motion.

## install

```bash
pip install -e ".[dev]"
MUJOCO_GL=egl pytest      # or MUJOCO_GL=osmesa without a GPU driver
```

reproduce the results:

```bash
MUJOCO_GL=egl python experiments/render_scenes.py
MUJOCO_GL=egl python experiments/synthetic_e2e.py
python experiments/identifiability.py
python experiments/optimizer_comparison.py
python experiments/camera_calibration.py
python experiments/heldout_validation.py
python experiments/joint_fit.py
```

a recorded clip (folder layout in the capture guide) is one call:

```python
from real2sim.pipeline import forecast_clip, run_clip, run_takes

run = run_clip("data/real/s1/slide_01")            # track, find the release, fit
print(forecast_clip("data/real/s1/slide_03", run.params).error_future)  # px on an unseen take

takes = run_takes(["data/real/s1/slide_01", "data/real/s1/slide_02"])  # two takes, shared physics
```

## status

synthetic pipeline done, real videos next. see [ROADMAP.md](ROADMAP.md) and [PROGRESS.md](PROGRESS.md).
