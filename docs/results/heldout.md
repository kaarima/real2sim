# Held-out validation (synthetic clips)

Calibrate on clips A and B of an object, then predict clip C, started differently.
C's own start (launch speed, drop height, release angle, sub-frame release time) is
fitted on its first 25 % with the physics fixed; the rest is a prediction. 320×240
pixel tracks with 0.5 px noise, median over 3 seeds.
Reproduce: `python experiments/heldout_validation.py`.

## Prediction error on the unseen 75 % of clip C (world RMS, cm)

| scene | default | single A | single B | joint A+B | true |
|---|---|---|---|---|---|
| sliding_block | 30.7 | 1.94 | 0.326 | 0.328 | 0.151 |
| rolling_cylinder | 21 | 0.531 | 0.361 | 0.475 | 0.334 |
| bouncing_ball | 15.1 | 0.126 | 0.306 | 0.205 | 0.124 |
| pendulum | 14.3 | 0.269 | 0.555 | 0.0544 | 0.055 |

Same in pixels (what the fit sees):

| scene | default | single A | single B | joint A+B | true |
|---|---|---|---|---|---|
| sliding_block | 85.6 | 5.49 | 1.09 | 0.971 | 0.718 |
| rolling_cylinder | 32.4 | 1.13 | 0.985 | 1.07 | 0.912 |
| bouncing_ball | 25.4 | 0.743 | 0.867 | 0.782 | 0.743 |
| pendulum | 29.3 | 0.876 | 1.31 | 0.722 | 0.726 |

## Calibrated physics (seed 0)

| scene | parameter | true | default | single A | single B | joint A+B |
|---|---|---|---|---|---|---|
| sliding_block | friction | 0.6 | 0.3 | 0.5866 | 0.6001 | 0.6003 |
| rolling_cylinder | rolling_friction | 0.004 | 0.002 | 0.004003 | 0.003989 | 0.003993 |
| bouncing_ball | restitution | 0.6 | 0.7 | 0.6013 | 0.6007 | 0.6017 |
| bouncing_ball | air_drag | 0.02 | 0.01 | 0.02109 | 0.01991 | 0.01983 |
| pendulum | length | 0.45 | 0.5 | 0.45 | 0.4499 | 0.4498 |
| pendulum | damping | 0.03 | 0.02 | 0.0324 | 0.03464 | 0.03015 |
| pendulum | frictionloss | 0.01 | 0.005 | 0.0001058 | 0.004307 | 0.008854 |

![held-out pendulum](heldout.png)

