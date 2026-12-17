# A policy with feedback: push a block onto a mark in two pushes

The block (hidden friction 0.55) must stop on a mark 0.3–1.2 m away. The robot's push
speed has 3% execution noise. An inverse policy learned from 300 simulated
tries in each training simulator is run open loop (1 push) or closed loop (2 pushes,
looking where the block stopped). `adapt` plans the second push with the real/sim
slide ratio measured on the first; `reserve` makes the first push stop short by 2
sigma of the slide's uncertainty as the training simulator sees it. A block can't be
pulled back: overshoot = ended more than 1 cm past the mark.
Mean over 3 seeds × 15 marks. Reproduce: `python experiments/feedback_policy.py`.

## Mean |error| cm / % within 2 cm / % overshoot

| training sim | 1 push | 2 pushes | 2 + adapt | 2 + adapt + reserve | reserve |
|---|---|---|---|---|---|
| default | 34 / 0 % / 0 % | 25 / 0 % / 0 % | 3.7 / 36 % / 29 % | 2.6 / 53 % / 29 % | 11% |
| wide DR | 42 / 0 % / 0 % | 47 / 2 % / 20 % | 70 / 2 % / 18 % | 77 / 0 % / 31 % | 61% |
| calibrated | 4.1 / 31 % / 42 % | 2 / 62 % / 29 % | 2.6 / 53 % / 29 % | 0.65 / 98 % / 18 % | 11% |
| calibrated DR | 4.1 / 31 % / 40 % | 2 / 62 % / 29 % | 2.6 / 49 % / 29 % | 0.63 / 98 % / 18 % | 11% |
| true | 3.9 / 33 % / 33 % | 2 / 67 % / 27 % | 2.6 / 53 % / 29 % | 0.61 / 96 % / 16 % | 11% |

Calibrated friction per seed: 0.544, 0.563, 0.548 (true 0.55, default 0.3).

![final error per mark](feedback_policy.png)

