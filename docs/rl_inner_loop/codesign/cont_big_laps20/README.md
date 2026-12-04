# Co-design results: `cont_big`, race of 20 laps

Design vector: arm [m], prop diameter [m], motor max thrust per unit [N], battery [Wh] (6S).
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.512 s, 1.779 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.474 | 1.731 | 15.0 | 4/4 | 2.472 |
| best catalog design [speed] (rank 4) | 0.105 | 0.127 | 15.4 | 48.8 | 221 | 5.83 | 41/41 | 2.665 | 1.895 | 23.2 | 4/4 | 2.649 |
| CMA-ES optimum [speed] | 0.099 | 0.136 | 20.5 | 54.2 | 251 | 7.12 | 41/41 | 2.392 | 2.381 | 20.5 | 4/4 | 2.385 |
| best catalog design [balanced] (rank 6) = best catalog design [budget] (rank 6) = best catalog design [efficiency] (rank 6) | 0.105 | 0.140 | 15.1 | 48.8 | 219 | 5.74 | 41/41 | 2.684 | 1.680 | 26.2 | 4/4 | 2.679 |
| CMA-ES optimum [balanced] | 0.113 | 0.160 | 11.0 | 21.9 | 188 | 5.30 | 41/41 | 2.779 | 0.948 | 20.7 | 4/4 | 2.771 |
| CMA-ES optimum [budget] | 0.095 | 0.133 | 11.0 | 26.3 | 176 | 5.35 | 41/41 | 2.773 | 1.144 | 20.7 | 4/4 | 2.760 |
| CMA-ES optimum [efficiency] | 0.129 | 0.180 | 11.0 | 19.1 | 199 | 5.19 | 41/41 | 2.851 | 0.832 | 20.6 | 4/4 | 2.849 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.966 | 0.980 | 1.076 | 3.700 | 400 |
| balanced | 0.5 | 0.5 | 1.841 | 1.943 | 2.086 | 4.700 | 400 |
| budget | 0.0 | 2.0 | 2.784 | 2.977 | 3.159 | 5.700 | 400 |
| efficiency | 2.0 | 0.0 | 2.107 | 2.388 | 3.010 | 5.700 | 400 |
