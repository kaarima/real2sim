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
1. **track**: get the motion out of the video (colour marker, background subtraction or a learned appearance
   model, each with a Kalman filter: `real2sim.tracking`, `real2sim.background`, `real2sim.appearance`)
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

(block, cylinder and pendulum: [synthetic end-to-end report](docs/results/synthetic_e2e.md))

- friction, rolling resistance, pendulum length/damping: recovered within 0.1–0.4 % from a 320×240 video
- restitution: within 0.3 % (bounces made the loss bumpy until the contact sub-steps, see below)
- skip the camera calibration and friction / pendulum length come out 2–6 % off; a ruler in the shot gets
  that down to ~0.2 %, a checkerboard to the noise level ([calibration report](docs/results/calibration.md))
- **predicting a clip it never saw**: calibrate on two clips, predict a third started differently. off by
  0.05–0.5 cm for the block, cylinder and pendulum (default parameters: 14–31 cm), 0.1–0.3 cm for the bouncing
  ball ([held-out report](docs/results/heldout.md))
- **training a policy in it**: a policy learned in the calibrated sim pushes a block to its target within
  0.6 cm and drops a ball to a bounce height within 0.1 cm; learned in the default sim it misses by 22 cm and
  9 cm ([policy transfer report](docs/results/policy_transfer.md))
- **with feedback**: pushing the block onto a mark in two pushes (look where it stopped, push the rest), the
  calibrated sim lands 98 % of marks within 2 cm (0.65 cm mean, as good as the true physics). the default sim
  needs to learn its friction error from the first push to get to 2.6 cm ([feedback report](docs/results/feedback_policy.md))
- **everything in one table**: [benchmark](docs/results/benchmark.md), and a [project page](docs/index.html)
  (serve the `docs/` folder with GitHub Pages)
- **the whole story in one document**: [technical report (draft)](docs/report/report.md): method, every
  synthetic result, limitations and what the first real session will test
- [synthetic end-to-end table](docs/results/synthetic_e2e.md) · [identifiability report](docs/results/identifiability.md) ·
  [optimizer comparison](docs/results/optimizers.md) · [what we learned](docs/results/README.md)

things worth knowing before filming anything:

- **a video can't weigh things.** scale every mass, damping and motor gain of the arm by the same factor and the
  motion is *exactly* the same. the sloppiness analysis finds this automatically. weigh one object and the
  problem goes away.
- **bounces are nasty to fit.** a tiny change in bounciness moves the third bounce by a whole frame, so the loss has
  many narrow valleys. fitting the first bounce first (a horizon curriculum) helps, and so does splitting every
  physics step near the floor into 16 smaller ones, so the bounce height no longer depends on where the impact
  falls between two steps.
- **film each motion more than once, started differently.** one pendulum swing can't tell air-like damping from
  dry friction in the pivot; two swings from different angles can, and predict a new swing 5× better.
- **gradients are fast but fragile.** Levenberg-Marquardt needs ~10× fewer simulations than CMA-ES on smooth
  motions and gets stuck on contact-rich or sloppy ones. CMA-ES is the default.

## filming your own

see the [capture guide](docs/capture_guide.md): tripod, checkerboard, three takes of each motion.
three trackers, picked by `"tracker"` in `clip.json`: a red tape marker (`real2sim.tracking`), background
subtraction for small or plain objects without tape (a ball, a pendulum bob, a can fitted at its centre with
`"target": "center"`; `real2sim.background`), and a
learned appearance tracker for a textured box (a MOSSE correlation filter from the clicked point,
`real2sim.appearance`). right after filming, `python experiments/check_session.py data/real/<session>` flags
the usual capture mistakes (too little rest, phone moved, exposure changed) and draws the track on each clip.
then `python experiments/fit_session.py data/real/<session> --joint` fits every clip (clips of the same object
together) and writes a `fit.json` next to it.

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
python experiments/heldout_validation.py    # ~35 min on a laptop CPU
python experiments/policy_transfer.py       # ~7 min
python experiments/feedback_policy.py       # ~2 min
MUJOCO_GL=egl python experiments/plain_tracking.py
python experiments/benchmark.py             # benchmark.md + docs/index.html from the reports above
```

## status

synthetic pipeline done, real videos next. see [ROADMAP.md](ROADMAP.md) and [PROGRESS.md](PROGRESS.md).
