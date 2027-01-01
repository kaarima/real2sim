# Progress

Newest entry first. Each entry: what was done, decisions, what's next.

## 2027-01-01
Done
- The 2-link arm can follow a recorded command: `TwoLinkArm.with_command(times, targets)`
  interpolates the joint targets (held at the log's ends) and starts the arm at rest at
  the first ones. Link lengths are parameters now (`link1`, `link2`, default 0.3 m), so a
  real arm's measured lengths go in `"known"`.
- `Scene.geometry`: measured sizes, left out of `physics()` like the start parameters, so
  a joint fit never shares or "calibrates" a link length.
- `clip.json` `"command": "command.csv"` and `data.read_command()`: header `t,q1,q2`
  (radians) or `t,q1_deg,q2_deg`, any clock. `Clip.scene()` gives the arm with that
  command; `run_clip`, `run_object` and `run_heldout` use it.
- Synthetic arm take (320×240, 30 fps, 2 s, command logged in degrees from t = 100 s):
  kp 30.02 for 30, damping 0.1499 for 0.15, start within 0.01 frame, 0.12 px rms.
- Capture guide: "Arm takes" section (plane, lengths, log format, motion, an example
  `clip.json`). 15 new tests, 268 pass, 10 skipped here.

Decisions
- One take, one command: the log lives in the clip folder, not in `clip.json`, so a tool
  can write it while the arm moves.
- Degrees accepted by header name, since many arm tools log degrees.
- The take needs ≥ 2 s of motion (guide asks for 3): on a 1.5 s synthetic take the gain,
  damping and start time traded off and damping came out 25 % off.

Next
- First real session after exams, now with 3 optional `arm_*` takes and their
  `command.csv` (same arm, three different commands) for when the real-arm work starts.

## 2026-12-31
Done
- `pipeline.run_heldout(clips, heldout, camera)`: calibrates on recorded clips of one
  object (`run_object`), then predicts another take of it. The take's start is fitted on
  its first quarter with the physics fixed; the rest is a pure prediction. The same is
  done with the scene's default physics, the number to beat. On a synthetic session
  (three pushes of a block, friction 0.5), friction from two pushes predicted the third
  with 1.0 px future error; the default friction (0.3) gave 37 px.
- `pipeline.heldout_session(folder)`: leave-one-out over every object with 3 or more
  takes, `heldout.json` next to each take. `fit_session.py --heldout` prints the table.
- Capture guide: the three takes of a motion share an `"object"` and start differently.
- 3 new tests. 253 pass, 10 skipped here.

Decisions
- Leave-one-out instead of one fixed held-out take: with 3 takes each one gets tested,
  and no take has to be marked in `clip.json`.
- Objects with fewer than 3 takes are skipped (one take left to calibrate on is a weak test).

Next
- M4: the first real session (clips listed in the 2026-12-26 entry), after exams; then
  `fit_session.py --heldout` on it ticks the real held-out item.

## 2026-12-30
Done
- `Scene.rollout` at a frame rate whose spacing is not a whole number of physics steps.
  1/240 s is 2.5 steps of 1/600 s; the rollout rounded to 2, so for a 240 fps slow-motion
  clip (the capture guide asks for one where the phone has it) the sim covered only 80 %
  of the video's time. On a synthetic 240 fps slide, friction came out 0.70 for a true
  0.45. Now the rollout steps past each frame time and interpolates the tracked point:
  0.45. Slides, rolls and the pendulum were hit; the ball (1/2400 s steps) was not.
- Frame rates that divide the step (30, 60, 120) take the old path, so their fits are
  unchanged.
- 10 new tests (240, 1000 and 29.97 fps on three scenes; a 240 fps fit). The OpenGL
  tests ran here today too: 260 passed, none skipped.

Decisions
- The rendered state at such a frame is the step just before it (at most 1/600 s off);
  only the tracked point, which the fit uses, is interpolated.

Next
- M4: the first real session (clips listed in the 2026-12-26 entry), after exams.

## 2026-12-29
Done
- `Problem(times=...)`: the fit samples the sim at each frame's own time, and the velocity
  loss differentiates with those times. On a slide with 3 dropped frames, treating the
  frames as evenly spaced gives friction 0.72 for a true 0.45; with the times, 0.45.
- `pipeline.clip_times()`: the file's stamps, scaled so the usual spacing is `clip.json`'s
  rate (slow-motion files still work). `run_clip` and `run_object` use them when the check
  finds dropped frames or an uneven rate; `fit.json` says `"uneven_frames"`.
- `check.repeated_frames()` missed every copy in an encoded file: a copy decodes about 5 grey
  levels off the frame it copies, and the limit was 2. Now 10.
- A repeated frame is left out of the fit (NaN in the track), since it shows the object a
  frame late.
- 8 new tests (one writes a file with a real gap with ffmpeg). Capture guide: such a take
  can still be used. 240 tests pass, 10 skipped here.

Decisions
- Stamps are used only when the frames are uneven, so every clip with even frames fits
  exactly as before.
- A new take is still advised: a dropped frame hides the motion it would have shown.

Next
- M4: the first real session (clips listed in the 2026-12-26 entry), after exams.

## 2026-12-28
Done
- `tracking.frame_times()`: each frame's time stamp from the file.
- `check.timing_problems()`: from the release on, warns about frames the phone dropped
  (gaps over 1.5x the usual spacing: how many, after which frame) and a variable frame
  rate (spacing varying by over 10 %).
- The fps check compares `clip.json` with the stamps' usual spacing when it has them.
  The header's rate is an average, so a clip with dropped frames used to be reported as
  a slow-motion mismatch.
- `check.repeated_frames()`: a frame that copies the one before while the object moves
  (low light: the phone fills a missed frame), so the object seems to stop for a frame.
- 8 new tests in `tests/test_check.py`, one writes a file with a real gap in its stamps
  with ffmpeg (skipped without it). Capture guide updated. 232 tests pass, 10 skipped here.

Decisions
- Only checked from the release on: a gap while the object rests changes nothing in the
  fit, which starts at the release.
- The fit still takes frames as evenly spaced. Using the stamps in the loss is left until
  a real clip shows the problem; the check asks for a new take first.

Next
- M4: the first real session (clips listed in the 2026-12-26 entry), after exams.

## 2026-12-27
Done
- `ClipMeta.load`: every problem in a `clip.json` is now a `ValueError` that starts with
  the file's path: broken JSON (with line and column), not an object, missing `scene` or
  `fps`, unknown keys, and anything `validate()` rejects.
- `Clip.require_video()`: no `video.mp4` gives a message naming what the folder holds
  instead (a phone's `IMG_1234.MOV`) and how to rename or convert it. Every read goes
  through it.
- `check_session.py` reports a clip it can't check and goes on with the others, instead
  of stopping at the first broken one. Capture guide says so.
- 3 new tests in `tests/test_data.py`. 224 tests pass, 10 skipped here (osmesa).

Decisions
- `Clip.open` still works without a video, so a session's `clip.json` files can be
  written before the takes are copied over.

Next
- M4: the first real session (clips listed in the 2026-12-26 entry), after exams.

## 2026-12-26
Done
- `experiments/joint_budget.py`: a block's friction fitted jointly from 2, 3 and 4 flat
  slides (5, 7, 9 parameters) at 150, 300, 600 and 1000 evaluations per parameter, 5 seeds.
  Results in `docs/results/joint_budget.md`, finding 13 in `docs/results/README.md`.
- `run_object` now gives CMA-ES 600 evaluations per parameter by default (was 300).
- `tests/test_joint_budget.py` checks the summary (loss ratio against the best budget on
  the same clips) and a short fit. 217 tests pass, 10 skipped here (osmesa).

Decisions
- 600, not 1000: both reach the same loss on every seed. At 300 the friction is fine
  (worst 1.7 %), but one 9-parameter run stopped with its loss 11 % above converged, and
  real clips with bounces or damping will be harder than these slides.
- The joint-session test now runs the default too (about 30 s on CPU): `run_session` passes
  its options to lone clips as well, so it can't take a budget per parameter.

Next
- M4: the first real session (`calib_checkerboard.mp4`, `board_in_plane.mp4`,
  `ruler.mp4`, 3 × `drop_*`, 3 × `pendulum_*`, 3 × `slide_*`; optional 3 × `roll_*`,
  flat or on a board with its angle noted; check each with `check_session.py`).
- Every roadmap item left needs those clips; until then, no new build items.

## 2026-12-25
Done
- `experiments/incline_joint.py`: a block's friction fitted jointly from two pixel-tracked
  slides (320×240, 0.5 px noise, 5 seeds): flat + flat, flat + 6° downhill, flat + 6°
  uphill, and the downhill pair with the angle written 0.5° too steep. Results in
  `docs/results/incline_joint.md`, finding 12 in `docs/results/README.md`.
- `friction_bias()`: the friction a tilted slide gives when its angle is written down
  wrong; `tests/test_incline_joint.py` checks it against the simulator (0.2 % downhill,
  1.1 % uphill: the formula ignores that the slide's direction turns too).
- Capture guide: when to use a board, and how well to measure its angle.
  225 tests pass with osmesa.

Decisions
- A tilted slide is no better than a second flat one for friction (median error 0.41 %
  vs 0.45 %, uphill 0.09 % but a wider interval). Boards stay for short tables and cans.
- A 0.5° angle error costs +2.9 % even next to a flat clip, and the Laplace interval
  doesn't show it, so the guide asks for 0.1–0.2°.
- 600 evaluations per parameter for this joint fit: at 150 it stopped up to 6 % off.

Next
- M4: the first real session (`calib_checkerboard.mp4`, `board_in_plane.mp4`,
  `ruler.mp4`, 3 × `drop_*`, 3 × `pendulum_*`, 3 × `slide_*`; optional 3 × `roll_*`,
  flat or on a board with its angle noted; check each with `check_session.py`).
- Check whether the default joint-fit budget in `run_object` (evals per parameter) is
  enough for 5+ parameters, given what this run showed.

## 2026-12-24
Done
- Inclined board for `slide_*` and `roll_*` clips: the sliding block and the rolling
  cylinder take an `incline` parameter in degrees (positive: launched downhill along +x,
  negative: uphill). The floor plane is tilted about y, the object starts resting on
  it and is launched along the slope. Default 0 leaves every flat model unchanged
  (no `quat` on the floor), so older clips and reports don't move.
- Checks (`tests/test_incline.py`): the block's stopping distance matches
  v² / 2g(μ cos θ − sin θ) within 1 % at ±5°; the object stays on the board; it starts
  at its height above the tilted surface; a rolling can gains (2/3) g sin θ downhill on
  top of the flat run's rolling resistance (within 10 %).
- Capture guide: `slide_*` may use a board too; how to measure the angle and write
  `"known": {"incline": 4.0}`. 222 tests pass with a rendering backend (osmesa).

Decisions
- `incline` is a start parameter, like the push speed: it belongs to the clip, not
  the object, so a joint fit can mix flat and tilted clips of the same object and
  carry its friction over. It is measured, never fitted.
- Tilt the floor, not gravity: the camera and the tracked points stay in the same
  world frame as before, so the camera calibration needs no change.

Next
- M4: the first real session (`calib_checkerboard.mp4`, `board_in_plane.mp4`,
  `ruler.mp4`, 3 × `drop_*`, 3 × `pendulum_*`, 3 × `slide_*`; optional 3 × `roll_*`,
  flat or on a board with its angle noted; check each with `check_session.py`).
- A synthetic check of whether a joint fit of one flat and one tilted slide recovers the
  friction better than two flat ones.

## 2026-12-23
Done
- A plain rolling can, no marker: scenes can offer more than one point to track
  (`Scene.targets`); the rolling cylinder has `"center"` (middle of its axis) next to the
  rim `"marker"`. `rollout`, `Problem`, `synthetic_video` and the pipeline take a
  `target`; `clip.json` takes `"target": "center"` with `"tracker": "background"`.
- Plain-tracking study with the can (marker painted blue): background subtraction lands
  0.36 px (0.47 max) from the can's centre, rolling resistance 0.3 % off (red rim
  marker 0.0 %); the appearance tracker loses it (24 % found). The other rows of the
  study came out identical to the Dec 20 run.
- Project page links the technical report; a test checks that every GitHub link on the
  committed page names a file that exists.
- Capture guide, README, findings and report updated (report numbers from the table).
  212 tests pass, none skipped.

Decisions
- Fit the plain can at its centre instead of estimating its rotation from the image.
  The middle of a cylinder's silhouette is the projection of its centre under an affine
  view (the cylinder is point-symmetric, and affine maps keep that): 0.4 px from the
  centre, 2.4 px from the end cap's middle on a rendered can. No texture or extra
  tracker needed.
- What the centre loses: rotation. In MuJoCo's soft contact the simulated can turns
  ~6 % slower than it rolls at rolling resistance 0.004 m (2.6 mm of creep over 4 m at
  0.0002 m). The marker sees that, the centre doesn't. A real can on a smooth board can
  slip too, so the guide keeps the marker for that case.
- The default target stays the marker everywhere, so every older clip and report is
  unchanged.

Next
- M4: the first real session (same list: `calib_checkerboard.mp4`, `board_in_plane.mp4`,
  `ruler.mp4`, 3 × `drop_*`, 3 × `pendulum_*`, 3 × `slide_*`; optional 3 × `roll_*` with a
  plain can now; check each with `check_session.py`).
- Inclined board: the guide lets `roll_*` and `slide_*` use a slope and asks for its
  angle, but the scenes only have a flat floor. Add an `incline` parameter (known, from
  the guide's measurement), with tests.

## 2026-12-22
Done
- M6: technical report draft, `docs/report/report.md` (~3.8k words): abstract, method
  (scenes, camera, trackers, fitting, uncertainty), the synthetic study section by
  section, using the calibrated sim, limitations, the first real session's clip list,
  commands to reproduce everything, 15 references. The text lives in
  `docs/report/template.md`; every number is a placeholder (`{{cell heldout.md |
  Prediction | pendulum | joint A+B}}`, `{{table ...}}`, `{{e2e scene param}}`,
  `{{eig scene}}`) that `real2sim.techreport` looks up in the result reports, and
  `experiments/tech_report.py` writes the report. A test fails if the committed report is
  out of date or links to a missing file.
- Reran the optimizer comparison with the sub-stepped ball: CMA-ES recovers it from 4/4
  starts (was 1/4), finite-difference LM from 3/4 (was 2/4). Other scenes unchanged.
- Reran the identifiability study: ball restitution 0.2 % over three seeds (was 1.3 %),
  every ±2σ interval covers the truth now (drop height was 2 of 3), so the "intervals
  overconfident on bounces" limitation is rechecked. The ball's sloppy direction is now
  exactly mass with air drag.
- Rendering tests run again here (EGL needed `libegl1`); 206 pass, none skipped.

Decisions
- The report is generated, not typed: rerunning an experiment then
  `python experiments/tech_report.py` updates every number, and a renamed column breaks
  the build instead of leaving a stale figure. Prose that compares with an older run
  ("1/4 before") is written by hand on purpose.
- The ball and the arm have relative eigenvalues of 1e-4 along directions that are exactly
  flat (doubling mass and drag, or all arm parameters, moves the track by 5e-16 m).
  Kept as a lesson in the report: call a direction unidentified with a threshold well
  above zero, finite differences through contacts and servos don't reach 1e-20.
- Markdown, not LaTeX, for now: it renders on GitHub and diffs well. A PDF can come from
  the same file once the real results are in.

Next
- M4: the first real session (unchanged list: `calib_checkerboard.mp4`,
  `board_in_plane.mp4`, `ruler.mp4`, 3 × `drop_*`, 3 × `pendulum_*`, 3 × `slide_*`; check
  each with `check_session.py`). Then held-out validation on them and their rows in the
  benchmark, the page and the report (Section 6.1 becomes a results section).
- Link the report from the project page (`docs/index.html`).
- A rolling can's rim point without a marker (needs the can's rotation).

## 2026-12-21
Done
- Prep for 1080p phone clips: `read_video(..., factor=s)` shrinks each frame while
  decoding (block average, corner kept as origin) into one preallocated array; tracks
  come back in full-size pixels with `Track.scaled(s)`, which is exact with pixel
  centres at +0.5. `run_clip`/`check_clip` pick the factor themselves when a clip
  wouldn't fit in ~1.5 GB (`choose_factor`; 5 s of 1080p at 120 fps -> 2), or take
  `"downscale"` from `clip.json`. `point` and `patch` stay in full-size pixels.
  A downscaled clip gives the same release frame and fit in the tests.
- Reran `synthetic_e2e.py` with the sub-stepped ball: restitution 0.24 % off (was 2.81 %),
  other scenes unchanged; GIFs for all five scenes now (pendulum and cylinder were
  missing), every GIF under 1.2 MB. The script also writes `synthetic_e2e.json`.
- M6: `real2sim.report` reads the reports back (JSON for end-to-end, the generated
  Markdown tables of held-out and policy transfer) and `experiments/benchmark.py`
  writes `docs/results/benchmark.md` (one calibration table, one "using the sim" table)
  and `docs/index.html`, a static project page with the side-by-side GIFs. Serve `docs/`
  with GitHub Pages to put it online.

Decisions
- The benchmark recomputes nothing: it only reads what the experiment scripts wrote, so
  it can't drift from the reports, and it takes a second. Held-out (35 min) wasn't rerun.
- Shrinking by a block average, not by skipping pixels: no aliasing, and the mapping back
  is a plain multiply. Default stays full size for clips that fit.

Next
- M4: the first real session (same list as Dec 20: checkerboard clips, 3 drops, 3 pendulum
  swings, 3 book slides; check each with `check_session.py`). Its clips then go into the
  benchmark and the page.
- M6: technical report (draft from `docs/results/README.md` findings).
- Regenerate identifiability and optimizer reports with the sub-stepped ball.

## 2026-12-20 (evening)
Done
- M3: `real2sim.background`: tracking by background subtraction for small or plain objects
  without a marker (a ball, a pendulum bob), all NumPy: empty scene from the clip itself
  (median of sampled frames), robust noise sigma, shadow test (darker by 0.3–0.8 with the
  same chromaticity), opening, connected components from row runs + union-find, the blob
  nearest the Kalman prediction with a sane area, centre over the blob's thick core.
  `clip.json` takes `"tracker": "background"` (`"marker"`, `"appearance"` too; default as before).
- Experiment `docs/results/plain_tracking.md` (rendered, sensor noise sigma 2): plain yellow
  ball 0.09 px mean (red marker 0.11), bob 0.16 px with its rod in view; restitution and
  damping within 0.1–0.2 %. White ball on light grey floor 0.9 px (restitution 0.8 %).
  Appearance tracker loses every plain object (15–32 % found). Plain block with its point
  and the offset kept: 1.5 px, friction 1.3 %.
- Prep for real clips: `real2sim.check` + `experiments/check_session.py`: per take, the
  release, rest time, tracked fraction, phone movement (phase correlation of first and last
  frame), exposure change, slow-motion fps mismatch, object at the image edge or too small;
  writes `check.png` with the track drawn. Capture guide: "Which tracker" table, checking
  each take on the spot, resolution/memory note.
- `render(..., marker_rgba=...)` repaints the marker (plain objects for tests).

Decisions
- Background from two half-clip medians, not one. A block that stops after 0.6 s and sits
  still for the rest of a 2.5 s clip *is* the plain median at its end position: the
  tracker lost it at 36 % of the clip. Where the halves disagree, the place that stands out
  from its ring of floor in the first frame (more than in the last) held the object at the
  start (use the second half there); elsewhere it stopped there (use the first half).
  Picking a single seed region first failed: shadows and the rod made more regions.
- Centre over the blob's core (opening with half its own inradius): a fixed 3x3 opening
  kept the 3 px pendulum rod where it crossed the floor (11 px error). Then edge pixels
  weighted by contrast: the binary centroid jittered 0.4 px at rest after mp4 compression,
  enough to put the detected release three frames early.
- Shadow ratio up to 0.8, not 0.95: a white ball's shaded underside was 0.8–0.95 of the
  floor and counted as shadow. MuJoCo's shadows are ~0.4.

Next
- M4: first real session. Tape is now optional for the ball and the pendulum. Videos to
  record (see `docs/capture_guide.md`, check each with `check_session.py`):
  `calib_checkerboard.mp4`, `board_in_plane.mp4`, `ruler.mp4`; 3 × `drop_*` (yellow
  tennis ball, `"tracker": "background"`, 120 fps if possible), 3 × `pendulum_*` (keys or a
  small bottle on a string, >= 10 s, background), 3 × `slide_*` (a book: red tape, or
  `"point"` with a textured cover).
- Video memory: read frames in chunks or downscale on read before 1080p clips.
- Regenerate the older reports with the sub-stepped ball; a rolling can's rim point
  without a marker (needs the can's rotation).

## 2026-12-20
Done
- Merged the daily branches into main. The Dec 15–17 line (joint fits, held-out
  validation, run_clip/run_session/run_object, domain randomization, policy transfer,
  feedback policy, appearance tracker) is the base. The Dec 18–19 line had started again
  from the old main and rebuilt held-out validation, the clip runner and joint fits under
  other names (`real2sim.heldout`, `real2sim.joint`, `forecast_clip`, `run_takes`); those
  are left out because `real2sim.validate`, `identify.JointProblem`, `run_object` and
  `run_session` already do the same.
- Kept from the Dec 18–19 line: contact sub-steps for the bouncing ball (`Scene._step`
  hook, `BouncingBall.contact_substeps = 16`). One step per 1/2400 s made the effective
  restitution a 2.2 % sawtooth in the impact phase, so the loss had narrow wells; now
  ~0.15 %. The impact-phase test is tightened to 0.4 % peak to peak, plus a test that only
  steps near the floor are split.
- Reran held-out validation: ball 0.13 / 0.31 / 0.21 cm (single A / single B / joint),
  0.12 cm with the true physics; was 3.0 / 4.8 / 4.4 cm. Restitution within 0.3 %, air drag
  within 6 %. Other scenes unchanged.
- Reran policy transfer: bounce policy from the calibrated sim misses by 0.10 cm, 100 % of
  targets within 2 cm (was 1.1 cm, 80 %); calibrated DR 0.17 cm.
- Finding from the Dec 19 work, worth keeping: fitting two pendulum swings jointly took dry
  friction from ~20 % to ~4 % off and damping from 0.6 % to 0.14 % off, with held-out
  error almost unchanged (the second swing pins a direction these forecasts don't need).

Decisions
- Daily work goes straight onto main from now on (pull first, tests green, then push).
- Not regenerated: identifiability, optimizer and synthetic end-to-end reports still
  show the ball before the contact sub-steps.

Next
- Regenerate the older reports with the sub-stepped ball.
- M4: record the first real session and run `run_session` on it.
- M3: objects without a marker.

## 2026-12-17
Done
- M5: `real2sim.feedback`: push a block onto a mark in several pushes, looking where it
  stopped before each one. `FeedbackController` sits on the same inverse policy learned
  from simulated tries: split the remaining distance over the pushes left; optional
  `adapt` (estimate the real/sim slide ratio from the pushes made, the real slide against
  the training sim's slide for the *commanded* speed); optional `reserve` (non-final pushes
  stop short on purpose, sized by `reserve_for(slide_spread(...))`: 2 sigma of execution
  noise plus what the sim's worlds disagree on). A push past the mark ends the episode.
- Experiment `docs/results/feedback_policy.md` (3 seeds × 15 marks, 0.3–1.2 m, 3 % speed
  noise): open loop the calibrated sim misses by 4.1 cm; two pushes 2 cm; two pushes +
  adapt + reserve 0.65 cm, 98 % within 2 cm, same as the true physics. Default sim: 34 cm
  open loop, 25 cm with plain feedback, 2.6 cm once it adapts.
- M3: `real2sim.appearance`: a learned tracker for objects without a coloured marker
  (MOSSE correlation filter from scratch: closed-form training in the Fourier domain on
  the first frame plus augmented copies, sub-pixel peak, PSR to report occlusions as lost,
  grid search around the prediction to find the object again, online update). Gray
  rendered sliding block: within 0.5 px of the true projection. `clip.json` takes
  `"point": [u, v]` (and `"patch"`) to use it in `run_clip` / `run_session`.

Decisions
- Adapt compares the real slide with the simulated slide of the speed the robot *asked
  for*: the robot never knows what its motor actually did. Comparing with the plan's own
  target instead also blames the policy's fit error on the physics.
- Plain feedback can't fix a biased simulator: each push still covers only what the bias
  allows (55 % with the default friction), so it only shrinks the miss. It has to learn.
- MOSSE over a learned keypoint network: it trains from the one frame the user clicks,
  in milliseconds, on CPU, and is ~200 lines of NumPy. A peak counts only if its PSR is
  at least 0.3× the recent median: during an occlusion a background patch scored ~9
  against ~60 for the object, got accepted with a fixed threshold and was learned into
  the filter.

Findings worth a look
- Adapting on one noisy push *adds* noise: with a calibrated sim, adapt alone is worse
  than plain feedback (2.6 vs 2 cm). The reserve fixes it: the last push is short, so a
  6 % error on it is small.
- Wide domain randomization fails outright with feedback (75+ cm): its inverse policy,
  regressed over worlds from ice to rubber, isn't even monotone in the distance.
- The appearance tracker loses (and correctly reports lost) small plain objects on a
  structured background: the pendulum bob starts on the horizon line and the filter
  learns the horizon; the 12 px ball is mostly background in a 48 px patch. On the
  rolling cylinder it follows the cylinder, 4–8 px from the rim point the sim tracks.

Next
- M4: first real session (video list in the 2026-12-14 entry); a textured book can now be
  filmed without tape (`point` in `clip.json`).
- M3: small or plain objects without a marker: background subtraction (tripod, static
  scene) before the correlation filter.
- Test suite ~85 s with OpenGL (> 1 min target): the joint-fit test (20 s) needs a
  cheaper setup; fewer evaluations alone make it miss the friction.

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
