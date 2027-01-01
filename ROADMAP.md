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
- [x] Learned tracker option: MOSSE correlation filter learned from the first frame (`clip.json` `point`)
- [x] Small or plain objects without a marker: background subtraction (`"tracker": "background"`); a plain rolling can is fitted at its centre (`"target": "center"`)
- [x] Synthetic-video end-to-end test: render → track → identify → compare to ground truth

## M4 – Real videos
- [x] Data format + capture guide for phone videos
- [x] Check a recorded take on the spot (`check_session.py`: rest, lost frames, phone moved, exposure, fps)
- [ ] Real experiments: sliding, falling, rolling objects; a robot arm
- [x] Held-out validation on synthetic clips (calibrate on two clips, predict a third started differently)
- [x] `run_clip` / `run_session`: recorded clip folder → release detection → fit → `fit.json`
- [x] Joint fit of a session's clips of one object (`run_object`, `run_session(joint=True)`)
- [ ] Held-out validation on the real clips (tooling ready: `run_heldout`, `heldout_session`, `fit_session.py --heldout`; needs the first real session)
- [x] Fit clips with dropped or repeated frames: frame times from the file's stamps, copied frames left out
- [x] Slow-motion clips (240 fps) whose frame spacing is not a whole number of sim steps
- [x] Inclined board for `roll_*` / `slide_*` clips (`"known": {"incline": deg}` in `clip.json`)
- [x] Synthetic check: a tilted slide in a joint friction fit, and what a wrong board angle costs (`experiments/incline_joint.py`)
- [x] Synthetic check: CMA-ES budget for joint fits of 5–9 parameters (`experiments/joint_budget.py`; default now 600 per parameter)
- [x] Arm takes: the arm follows the take's own command log (`command.csv`), link lengths in `"known"`, capture guide section

## M5 – Robot learning use
- [x] Train a simple policy in the calibrated vs. uncalibrated sim, compare transfer (synthetic "real" world)
- [x] Domain-randomization ranges derived from parameter uncertainty
- [ ] Same comparison with the policy run on the real objects (needs the first real session)
- [x] A policy with feedback (several actions, a state): push the block onto a mark in two pushes

## M6 – Release
- [x] Side-by-side GIFs, benchmark table, project page (synthetic: `experiments/benchmark.py` → `docs/results/benchmark.md`, `docs/index.html`; real clips join once recorded)
- [x] Technical report draft (`docs/report/report.md`, numbers filled from `docs/results` by `experiments/tech_report.py`; real clips join once recorded)
