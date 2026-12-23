# Tracking without the red marker

Rendered clips (320x240, 30 fps, 0.5 s at rest first, sensor noise sigma 2). Error = distance
from the true projection of the point the simulator tracks (the plain can: its centre),
over all frames. Fit = the scene's free parameters fitted to that track; the worst
relative error among them.
Command: `MUJOCO_GL=egl python experiments/plain_tracking.py`.

| scene | object | tracker | found | error mean / max (px) | fit: worst param error | fit RMSE (px) |
|---|---|---|---|---|---|---|
| sliding_block | red marker | marker | 100 % | 0.11 / 0.29 | 0.0 % (friction) | 0.09 |
| sliding_block | plain blue | appearance | 22 % | 0.05 / 0.23 | no fit (lost) |  |
| sliding_block | plain blue | background | 100 % | 1.48 / 2.50 | 1.3 % (friction) | 0.18 |
| bouncing_ball | red marker | marker | 100 % | 0.12 / 0.35 | 0.2 % (restitution) | 0.08 |
| bouncing_ball | yellow | appearance | 32 % | 0.07 / 0.24 | no fit (lost) |  |
| bouncing_ball | yellow | background | 100 % | 0.09 / 0.27 | 0.1 % (restitution) | 0.07 |
| bouncing_ball | white | appearance | 28 % | 0.04 / 0.13 | no fit (lost) |  |
| bouncing_ball | white | background | 100 % | 0.91 / 1.46 | 0.8 % (restitution) | 0.70 |
| pendulum | red marker | marker | 100 % | 0.11 / 0.30 | 0.1 % (damping) | 0.08 |
| pendulum | yellow | appearance | 15 % | 0.22 / 0.55 | no fit (lost) |  |
| pendulum | yellow | background | 100 % | 0.16 / 0.43 | 0.2 % (damping) | 0.09 |
| pendulum | white | appearance | 15 % | 0.26 / 0.85 | no fit (lost) |  |
| pendulum | white | background | 100 % | 0.33 / 0.95 | 0.5 % (damping) | 0.18 |
| rolling_cylinder | red marker | marker | 100 % | 0.16 / 0.37 | 0.0 % (rolling_friction) | 0.13 |
| rolling_cylinder | plain blue | appearance | 24 % | 0.12 / 0.64 | no fit (lost) |  |
| rolling_cylinder | plain blue | background | 100 % | 0.36 / 0.47 | 0.3 % (rolling_friction) | 0.20 |
