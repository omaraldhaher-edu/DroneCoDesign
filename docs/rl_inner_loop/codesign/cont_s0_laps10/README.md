# Co-design results: `cont_s0`, race of 10 laps

Design vector: arm [m], prop diameter [m], motor max thrust per unit [N], battery [Wh] (6S).
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.853 s, 1.614 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.800 | 1.585 | 16.4 | 4/4 | 2.802 |
| best catalog design [speed] (rank 10) = best catalog design [balanced] (rank 10) = best catalog design [budget] (rank 10) = best catalog design [efficiency] (rank 10) | 0.105 | 0.140 | 15.1 | 23.3 | 207 | 6.83 | 41/41 | 2.759 | 1.357 | 15.5 | 4/4 | 2.750 |
| CMA-ES optimum [speed] | 0.122 | 0.164 | 22.0 | 27.5 | 265 | 8.39 | 40/41 | 2.580 | 1.655 | 14.9 | 4/4 | 2.571 |
| CMA-ES optimum [balanced] | 0.095 | 0.135 | 11.0 | 15.1 | 171 | 5.87 | 41/41 | 2.896 | 0.964 | 14.1 | 4/4 | 2.886 |
| CMA-ES optimum [budget] | 0.095 | 0.133 | 11.0 | 15.0 | 171 | 5.88 | 41/41 | 2.891 | 0.973 | 13.9 | 4/4 | 2.887 |
| CMA-ES optimum [efficiency] | 0.109 | 0.153 | 11.0 | 15.0 | 181 | 5.67 | 41/41 | 2.960 | 0.855 | 15.8 | 4/4 | 2.966 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.915 | 0.929 | 0.981 | 1.000 | 400 |
| balanced | 0.5 | 0.5 | 1.736 | 1.812 | 1.900 | 2.000 | 400 |
| budget | 0.0 | 2.0 | 2.639 | 2.868 | 2.938 | 3.000 | 400 |
| efficiency | 2.0 | 0.0 | 2.140 | 2.328 | 2.701 | 3.000 | 400 |
