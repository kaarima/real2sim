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
| bounce | 9.7 / 15 / 0 % | 4.6 / 11 / 22 % | 0.1 / 0.21 / 100 % | 0.17 / 0.43 / 100 % | 0.056 / 0.13 / 100 % |

## What the calibration found (seed 0)

| task | parameter | true | default | calibrated | DR range (2 sigma) |
|---|---|---|---|---|---|
| push | friction | 0.55 | 0.3 | 0.5442 | 0.5231 – 0.5662 |
| bounce | restitution | 0.55 | 0.7 | 0.5514 | 0.5293 – 0.5734 |
| bounce | air_drag | 0.05 | 0.01 | 0.04996 | 0.04802 – 0.05198 |

![errors per target](policy_transfer.png)

