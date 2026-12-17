# Capture guide: phone videos for real2sim

The goal is a video from which a colour tracker can follow one marker and a known
camera geometry turns pixels into metres. A few minutes of care at capture time
saves hours of fiddling later.

## Equipment

- A phone that can record **60 fps** (120/240 fps slow-motion is even better for
  bounces). Lock exposure/focus (long-press on the subject in most camera apps).
- A **tripod or a stack of books**. The phone must not move during a clip.
- **Red marker**: a 1–2 cm dot of matte red tape or paper (glossy tape reflects the
  light and turns white). Nothing else red in view (sweaters, cables, logos).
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
held out for validation).

| clip | what to do | known quantities to note |
|---|---|---|
| `slide_*` | Push a box (book, wooden block) along a table so it slides 30–80 cm and stops. Marker on its side, facing the camera. | mass (scale), surface materials |
| `drop_*` | Drop a ball (tennis/ping-pong/rubber) from 0.5–1 m next to the ruler, let it bounce until it stops. Use 120/240 fps if available. | mass, diameter, drop height |
| `roll_*` | Roll a can / cylinder across the floor or a slightly inclined board; marker near the rim of the end cap facing the camera. | mass, radius, incline angle |
| `pendulum_*` | A weight (keys, bottle) on a string from a fixed hook, released from ~45°, recorded for ≥ 10 s. Marker on the weight. | string length (pivot → centre of weight), mass |
| `arm_*` | (optional) Any robot arm or a 2-link Lego/cardboard arm moving in a vertical plane; marker on the end effector. | link lengths, commanded trajectory if any |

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
  "marker": {"hue": 0, "hue_tol": 20},
  "start_frame": null,
  "end_frame": null,
  "scale_m_per_px": null,
  "object": "tennis_ball",
  "notes": "tennis ball on wooden floor"
}
```

`start_frame` is the last frame before the release. Leave it `null`: the release is
found automatically from the ~1 s at rest at the start of the clip, and the fit adds
`time_offset` (where between two frames the release happened). Set it by hand only if
detection picks the wrong frame.

No marker on the object? Add `"point": [u, v]`: the pixel (in the first frame) of the
point the simulator tracks (the block's top-face centre, the can's axle). The clip is
then tracked by the object's appearance (`real2sim.appearance.track_object`) instead of
its colour. This works for a textured object that fills a good part of a 48 px patch
(`"patch"` changes the size): a book, a printed box. It does not work for small plain
objects against a busy background (a ball, a pendulum bob), and on a rolling object it
follows the object, not a point on its rim. Leave `scale_m_per_px` empty when a checkerboard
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
```

`calibrate_from_frames(frames, fps, scene, view, ...)` then maps the tracked pixels
into the simulator's camera before fitting. Without a board, use
`calib.view_from_ruler(p_a, p_b, (x_a, z_a), (x_b, z_b), image_size, fovy)` with the
pixel positions of the two ruler marks and their (x, z) in the plane of motion.

## Checklist before leaving

- [ ] the marker is visible and in focus in every frame of every clip
- [ ] nothing else red in view
- [ ] phone did not move between calibration clip and motion clips
- [ ] top-left inner corner of the upright board measured (x, z)
- [ ] masses / lengths written down in each `clip.json`
- [ ] 3 repetitions of each motion
