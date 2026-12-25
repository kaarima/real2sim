# A tilted slide in a joint friction fit (synthetic)

Friction 0.3 fitted jointly from two slides of the same block; each clip's launch
speed and sub-frame release time are fitted too. 320×240 pixel tracks at 30 fps with
0.5 px noise, 1.2 s per clip, 5 seeds.
Reproduce: `python experiments/incline_joint.py`.

| clips | median abs. error | worst error | ±1σ (Laplace, median) |
|---|---|---|---|
| flat + flat | 0.45 % | -0.95 % | 0.39 % |
| flat + 6° down | 0.41 % | -0.59 % | 0.36 % |
| flat + 6° up | 0.09 % | +1.18 % | 0.66 % |
| flat + 6° down, angle read as 6.5° | 2.88 % | +3.56 % | 0.53 % |

A tilted slide alone with its angle read 0.5° too steep would give friction 0.3090
(+3.0 %), from mu' cos t' - sin t' = mu cos t - sin t.
