# Capture guide: phone videos for real2sim

The goal is a video from which a tracker can follow one object and a known camera
geometry turns pixels into metres. A few minutes of care at capture time saves hours
of fiddling later.

## Equipment

- A phone that can record **60 fps** (120/240 fps slow-motion is even better for
  bounces). Lock exposure/focus (long-press on the subject in most camera apps).
  720p is plenty (the trackers are sub-pixel). Clips are read into memory; one that
  wouldn't fit in ~1.5 GB (5 s at 1080p and 120 fps is ~3.7 GB) is shrunk while reading
  (by 2 for that one) and the track scaled back to full-size pixels. Set `"downscale"`
  in `clip.json` to choose the factor yourself. Short clips are still easier to check.
- A **tripod or a stack of books**. The phone must not move during a clip.
- **Red marker** (optional, see *Which tracker* below): a 1–2 cm dot of matte red tape
  or paper (glossy tape reflects the light and turns white). Nothing else red in view
  (sweaters, cables, logos).
- A **ruler or tape measure**, a kitchen scale, and a printed **checkerboard**
  (e.g. 9×6 inner corners, 25 mm squares, printed at 100 % scale, glued to cardboard).
- Plain, well-lit background; daylight or several lamps (avoid flicker from cheap LEDs
  at high frame rates).

## Camera setup (same for every clip of a session)

1. Put the phone ~1–1.5 m from the motion, lens at roughly the height of the motion,
   looking **perpendicular to the plane of motion** (side view).
2. Use the main (1×) lens, no zoom, landscape orientation. Turn off stabilisation if
   the phone allows it (it crops and warps frames).
3. Record **one calibration clip** first (`calib_checkerboard.mp4`): hold the board
   with its long side horizontal and move it **slowly** through the view for ~20 s,
   tilted ±30–40° in different directions, close to the corners and edges of the image
   too. Pause briefly at each pose (blurred frames are skipped). Then do not touch the
   phone or the zoom for the rest of the session.
4. **Board in the plane of motion** (`board_in_plane.mp4`, 2 s): stand the board upright
   exactly where the motion will happen (e.g. against the side of the sliding path),
   long side horizontal, facing the phone. Measure where its **top-left inner corner**
   is: x along the motion and height z above the table/floor, in metres. This fixes
   where the phone is in the scene.
5. Put the ruler **in the plane of motion** and record 2 s of it (`ruler.mp4`). This is
   the fallback if the board clips fail: two marks of known position give scale, roll
   and position, but not lens distortion or tilt (see `docs/results/calibration.md`).

## Clips

For every clip: start recording, wait ~1 s with the object at rest, release it, wait
until it is at rest again, stop. Record each motion **3 times** (2 for fitting, 1
held out for validation). Give the three takes the same `"object"` in `clip.json`, and
start them differently (a softer and a harder push, two drop heights): a held-out take
started like the others tests little.

| clip | what to do | known quantities to note |
|---|---|---|
| `slide_*` | Push a box (book, wooden block) along a table or a slightly inclined board so it slides 30–80 cm and stops. Marker on its side, facing the camera. | mass (scale), surface materials, incline angle |
| `drop_*` | Drop a ball (tennis/ping-pong/rubber) from 0.5–1 m next to the ruler, let it bounce until it stops. Use 120/240 fps if available. | mass, diameter, drop height |
| `roll_*` | Roll a can / cylinder across the floor or a slightly inclined board, its end cap facing the camera. Marker near the rim of that end cap, or none with `"tracker": "background"` and `"target": "center"`. | mass, radius, incline angle |
| `pendulum_*` | A weight (keys, bottle) on a string from a fixed hook, released from ~45°, recorded for ≥ 10 s. Marker on the weight. | string length (pivot → centre of weight), mass |
| `arm_*` | A robot arm whose base stays still, moving two joints in a vertical plane that faces the camera; marker on the end effector. See [Arm takes](#arm-takes). | link lengths, the command log (`command.csv`) |

## Arm takes

A robot arm (a desktop 5/6-axis arm, or a 2-link Lego/cardboard arm with hobby servos)
is fitted as the planar 2-link arm: the shoulder and elbow move, every other joint stays
locked. What comes out is the servo gain (`kp`), the joint damping and, less well, the
link masses.

- **Plane**: the two moving joints' axes point at the phone, so the arm moves in a plane
  facing it. Camera ~1.5–2 m away, the whole reach in the frame.
- **Lengths**: `link1` = shoulder axis → elbow axis, `link2` = elbow axis → marker centre,
  with a ruler, to the millimetre. They go in `"known"`.
- **Command log**: save the joint targets the arm was sent, one row per command, as
  `command.csv` next to `video.mp4`: header `t,q1,q2` (seconds, radians) or
  `t,q1_deg,q2_deg` (degrees). `t` can be any clock; the first row is when the arm was
  sent moving. q1 is the shoulder angle from horizontal, q2 the elbow angle relative to
  the upper link, both counter-clockwise as the phone sees them.
- **Motion**: the arm rests ~1 s at the first targets, then follows the log for at least
  3 s. Smooth targets (sines, 0.5–1 Hz, 20–40° swings) are enough. On a synthetic 1.5 s
  take the gain, the damping and the moment of the start traded off against each other
  (damping 25 % off); 2 s brought them within 0.1 %.
- **Masses**: weigh the links if you can take them off; otherwise leave `mass1`/`mass2`
  free and expect wide intervals.

```json
{"scene": "two_link_arm", "fps": 30, "command": "command.csv",
 "known": {"link1": 0.28, "link2": 0.33, "mass1": 0.5, "mass2": 0.3},
 "free": ["kp", "damping"], "object": "arm"}
```

Record three takes with different commands: `fit_session.py --heldout` then checks that the
gain and damping from two of them predict the third.

## Which tracker

Set `"tracker"` in `clip.json`. Leaving it out picks `marker`, or `appearance` when a
`point` is given.

| tracker | use it for | needs |
|---|---|---|
| `marker` | anything you can stick red tape on | the red dot visible in every frame, nothing else red |
| `background` | a ball, a pendulum bob, any small or plain object, no tape; a plain can with `"target": "center"` | the phone on a tripod, nothing else moving after the release |
| `appearance` | a textured box or book (`"point"` required) | texture that fills a good part of a 48 px patch |

`background` subtracts the empty scene: it learns the scene from the clip itself (no
separate empty shot is needed), ignores shadows and thin strings, and copes with the
object resting at the start and at the end. What it needs from you:

- **Tripod, locked exposure and focus.** Every pixel that changes looks like the object.
- **Nobody moves in view after the release**: hands out of the picture, no people
  walking behind. Your hand at the release is fine, it is gone a frame later.
- **An object whose colour differs from what is behind it**: a yellow tennis ball on a
  grey floor is ideal. A white ball on a light grey floor loses its shaded underside
  and comes out ~0.7 px too high (see `docs/results/plain_tracking.md`).
- For a box, add `"point"`: the pixel (first frame) of the point the simulator tracks
  (the block's top-face centre). Without it the tracker follows the middle of what it
  sees. For a ball or a bob leave `point` out: the middle is what the sim tracks.

## Check each take on the spot

Copy the clip to the laptop and run

```
python experiments/check_session.py data/real/<session>
```

It runs the clip's tracker and prints, per clip, where the release is, how long the
object rested before it, how much of the motion was tracked, and warnings for the usual
mistakes (too little rest, the object lost or leaving the image, the phone moved, the
exposure changed, a slow-motion file whose frame rate doesn't match `clip.json`,
frames the phone dropped or spaced unevenly, which it reads from the file's time
stamps, and frames it repeated to fill a gap). It also writes `check.png` with the tracked path drawn on the first frame. Film again
while everything is still set up.

A take with a few dropped frames or an uneven frame rate can still be used: the fit
places each frame at its time stamp instead of taking them as evenly spaced
(`fit.json` then says `"uneven_frames": true`). A new take is still better, since a
dropped frame hides the motion it would have shown.

A clip it can't check at all is listed with the reason and the others are still
checked: a typo in `clip.json` (it names the file, the line and the column) or a take
not yet renamed to `video.mp4` (it names the file it found instead, such as
`IMG_1234.MOV`).

## Folder layout

```
data/real/<session>/
  calib_checkerboard.mp4
  board_in_plane.mp4
  ruler.mp4
  view.json            (written by the code below)
  slide_01/
    video.mp4
    clip.json
  drop_01/
    video.mp4
    clip.json
  ...
```

`clip.json` (see `real2sim.data.ClipMeta`):

```json
{
  "scene": "bouncing_ball",
  "fps": 120,
  "known": {"mass": 0.057, "drop_height": 0.80},
  "free": ["restitution", "air_drag", "lateral_velocity"],
  "tracker": "background",
  "start_frame": null,
  "end_frame": null,
  "scale_m_per_px": null,
  "object": "tennis_ball",
  "notes": "tennis ball on wooden floor"
}
```

On an inclined board, measure its angle (phone level app, or rise over run:
`atan(rise / run)` in degrees) and give it as a known value of the `slide_*` or
`roll_*` clip: `"known": {"incline": 4.0}`. Positive means the object is pushed
downhill, negative uphill. Leave it out (0) for a flat table or floor.
For friction a flat table is as good as a board, so tilt only when you need to (a short
table, a can that won't keep rolling). Then measure the angle to 0.1–0.2°: 0.5° off moves
the fitted friction by ~3 % (`docs/results/incline_joint.md`).

`start_frame` is the last frame before the release. Leave it `null`: the release is
found automatically from the ~1 s at rest at the start of the clip, and the fit adds
`time_offset` (where between two frames the release happened). Set it by hand only if
detection picks the wrong frame.

No marker on the object? Use `"tracker": "background"` for a ball or a bob, or
`"point": [u, v]` (the pixel of the tracked point in the first frame) for a textured
box: see *Which tracker* above. `"patch"` changes the appearance tracker's patch size.
`"point"` and `"patch"` are always in full-size pixels, also with `"downscale"`.
A plain rolling can works too: `"tracker": "background"` finds the middle of its
silhouette, and `"target": "center"` tells the fit that this is the can's centre (the
middle of its axis), not a point on its rim. The centre says nothing about the can's
turning, so a can that slips on a smooth board needs the marker. Leave `scale_m_per_px` empty when a checkerboard
calibration exists. Give every clip of the same object the same `object` name: with
`--joint` they are fitted together (one restitution for the ball, its own drop for
each clip), which pins the physics down better than any single clip.

## From the calibration clips to the simulator's camera

```python
from real2sim import calib
from real2sim.tracking import read_video

pattern, square = (9, 6), 0.025          # inner corners, square size in metres
cam = calib.calibrate_from_video("data/real/s1/calib_checkerboard.mp4", pattern, square)
print(cam.rms, cam.view_rms)             # aim for < 0.5 px; check no view is far off
cam.save("data/real/s1/camera.json")

frames, _ = read_video("data/real/s1/board_in_plane.mp4", max_frames=1)
corners = calib.detect_corners(frames[0], pattern)
R, t, rms = cam.board_pose(calib.board_points(pattern, square), corners)
view = calib.view_from_board(cam, R, t, calib.upright_board(top_left=(0.10, 0.25)))
print(view.camera, view.roll)            # the camera to pass to the pipeline
view.save("data/real/s1/view.json")      # used by run_session
```

Then fit every clip of the session (writes `fit.json` next to each `clip.json`):

```
python experiments/fit_session.py data/real/s1            # each clip alone
python experiments/fit_session.py data/real/s1 --joint    # clips of one object together
python experiments/fit_session.py data/real/s1 --heldout  # each take predicted from the others
```

`--heldout` writes `heldout.json` next to each take of an object with 3 or more takes:
the physics comes from the other takes, the take's own start from its first quarter, and
`rmse_future_px` is the error on the rest, next to `default_rmse_future_px` with the
scene's default physics. On a synthetic block the two were 1.0 px and 37 px.

`calibrate_from_frames(frames, fps, scene, view, ...)` then maps the tracked pixels
into the simulator's camera before fitting. Without a board, use
`calib.view_from_ruler(p_a, p_b, (x_a, z_a), (x_b, z_b), image_size, fovy)` with the
pixel positions of the two ruler marks and their (x, z) in the plane of motion.

## Checklist before leaving

- [ ] `check_session.py` prints OK for every clip
- [ ] the marker (if used) is visible and in focus in every frame of every clip
- [ ] nothing else red in view (marker) / nothing else moving (background)
- [ ] phone did not move between calibration clip and motion clips
- [ ] top-left inner corner of the upright board measured (x, z)
- [ ] masses / lengths written down in each `clip.json`
- [ ] 3 repetitions of each motion
