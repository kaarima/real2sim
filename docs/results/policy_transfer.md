# Policy transfer: default vs calibrated simulator (synthetic real world)

A policy maps a target (slide distance, first-bounce height) to one action (push
speed, drop height). It is learned from 300 simulated tries in each training
simulator, then run in the real world on 15 targets. The real world is the simulator
with hidden physics, calibrated from one tracked clip (0.5 px noise, unknown sub-frame
release, a different start than the task). Mean over 3 seeds.
Reproduce: `python experiments/policy_transfer.py`.

## Error in the real world (mean |error| cm / worst cm / % of targets within 2 cm)

| task | default | wide DR | calibrated | calibrated DR | true |
|---|---|---|---|---|---|
| push | 22 / 36 / 0 % | 45 / 1.2e+02 / 2 % | 0.6 / 1 / 100 % | 0.58 / 1 / 100 % | 0.016 / 0.028 / 100 % |
| bounce | 9.3 / 14 / 0 % | 4.4 / 9.5 / 29 % | 1.1 / 2.6 / 80 % | 2.5 / 6 / 58 % | 0.87 / 2 / 98 % |

## What the calibration found (seed 0)

| task | parameter | true | default | calibrated | DR range (2 sigma) |
|---|---|---|---|---|---|
| push | friction | 0.55 | 0.3 | 0.5442 | 0.5231 – 0.5662 |
| bounce | restitution | 0.55 | 0.7 | 0.5409 | 0.5192 – 0.5625 |
| bounce | air_drag | 0.05 | 0.01 | 0.04392 | 0.04221 – 0.04569 |

![errors per target](policy_transfer.png)

