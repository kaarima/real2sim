# Joint-fit budget per parameter (synthetic)

Friction 0.3 fitted jointly from 2-4 flat slides of one block (launch speeds
1.3, 1.7, 2.1, 2.5 m/s); each clip's speed and sub-frame release time
are fitted too. 320×240 pixel tracks at 30 fps with 0.5 px noise, 5 seeds,
CMA-ES with one restart; the budget is per run and per free parameter.
Loss ratio: worst run's loss over the best loss any budget reached on the same clips.
Reproduce: `python experiments/joint_budget.py`.

| clips | parameters | evals / parameter | median abs. error | worst error | worst loss ratio |
|---|---|---|---|---|---|
| 2 | 5 | 150 | 4.03 % | +18.56 % | 8.92 |
| 2 | 5 | 300 | 0.37 % | +1.67 % | 1.01 |
| 2 | 5 | 600 | 0.86 % | +1.65 % | 1.00 |
| 2 | 5 | 1000 | 0.86 % | +1.65 % | 1.00 |
| 3 | 7 | 150 | 2.62 % | +14.38 % | 8.60 |
| 3 | 7 | 300 | 0.28 % | +0.79 % | 1.03 |
| 3 | 7 | 600 | 0.05 % | +0.81 % | 1.00 |
| 3 | 7 | 1000 | 0.05 % | +0.81 % | 1.00 |
| 4 | 9 | 150 | 3.97 % | -6.71 % | 16.56 |
| 4 | 9 | 300 | 0.26 % | -0.33 % | 1.11 |
| 4 | 9 | 600 | 0.10 % | +0.30 % | 1.00 |
| 4 | 9 | 1000 | 0.10 % | +0.33 % | 1.00 |
