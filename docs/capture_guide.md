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
3. Record **one calibration clip** first: slowly move the checkerboard through the
   view (tilted at various angles, near the corners too) for ~20 s. Then do not touch
   the phone or the zoom for the rest of the session.
4. Put the ruler **in the plane of motion** and record 2 s of it (scale reference).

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
  ruler.mp4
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
  "start_frame": 0,
  "end_frame": null,
  "scale_m_per_px": null,
  "notes": "tennis ball on wooden floor"
}
```

`start_frame` is the first frame of the free motion (release); frames before it are
ignored. Leave `scale_m_per_px` empty when a checkerboard calibration exists.

## Checklist before leaving

- [ ] the marker is visible and in focus in every frame of every clip
- [ ] nothing else red in view
- [ ] phone did not move between calibration clip and motion clips
- [ ] masses / lengths written down in each `clip.json`
- [ ] 3 repetitions of each motion
