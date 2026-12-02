# Co-design results: `cond_dr_s1`, race of 20 laps

Design vector: arm [m], prop diameter [m], motor max thrust per unit [N], battery [Wh] (6S).
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.873 s, 1.630 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.830 | 1.596 | 16.3 | 4/4 | 2.826 |
| best catalog design [speed] (rank 4) | 0.105 | 0.127 | 15.4 | 48.8 | 221 | 5.83 | 41/41 | 2.965 | 1.683 | 26.1 | 4/4 | 2.961 |
| CMA-ES optimum [speed] | 0.107 | 0.141 | 17.4 | 38.6 | 230 | 6.81 | 41/41 | 2.805 | 1.662 | 20.9 | 4/4 | 2.805 |
| best catalog design [balanced] (rank 6) = best catalog design [budget] (rank 6) = best catalog design [efficiency] (rank 6) | 0.105 | 0.140 | 15.1 | 48.8 | 219 | 5.74 | 41/41 | 2.980 | 1.506 | 29.2 | 4/4 | 2.971 |
| CMA-ES optimum [balanced] | 0.095 | 0.134 | 12.2 | 29.5 | 185 | 5.67 | 41/41 | 3.014 | 1.212 | 21.9 | 4/4 | 2.997 |
| CMA-ES optimum [budget] | 0.096 | 0.134 | 11.7 | 27.2 | 182 | 5.59 | 40/41 | 3.045 | 1.170 | 20.9 | 4/4 | 3.015 |
| CMA-ES optimum [efficiency] | 0.118 | 0.163 | 15.1 | 29.3 | 220 | 6.34 | 39/41 | 2.906 | 1.234 | 21.4 | 3/4 | 2.948 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.987 | 1.003 | 1.050 | 3.035 | 400 |
| balanced | 0.5 | 0.5 | 1.887 | 1.944 | 2.052 | 4.035 | 400 |
| budget | 0.0 | 2.0 | 2.789 | 2.985 | 3.129 | 5.035 | 400 |
| efficiency | 2.0 | 0.0 | 2.558 | 2.683 | 2.967 | 5.035 | 400 |
