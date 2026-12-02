# Co-design results: `cont_s1`, race of 20 laps

Design vector: arm [m], prop diameter [m], motor max thrust per unit [N], battery [Wh] (6S).
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.854 s, 1.583 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.829 | 1.540 | 16.9 | 4/4 | 2.814 |
| best catalog design [speed] (rank 4) | 0.105 | 0.127 | 15.4 | 48.8 | 221 | 5.83 | 41/41 | 2.956 | 1.724 | 25.5 | 4/4 | 2.952 |
| CMA-ES optimum [speed] | 0.122 | 0.163 | 21.2 | 45.1 | 268 | 7.35 | 40/41 | 2.699 | 1.862 | 21.8 | 4/4 | 2.684 |
| best catalog design [balanced] (rank 6) = best catalog design [budget] (rank 6) = best catalog design [efficiency] (rank 6) | 0.105 | 0.140 | 15.1 | 48.8 | 219 | 5.74 | 41/41 | 2.969 | 1.553 | 28.3 | 4/4 | 2.954 |
| CMA-ES optimum [balanced] | 0.118 | 0.166 | 11.0 | 20.2 | 190 | 5.30 | 41/41 | 3.070 | 0.858 | 21.2 | 4/4 | 3.071 |
| CMA-ES optimum [budget] | 0.096 | 0.110 | 11.0 | 32.7 | 180 | 5.09 | 39/41 | 3.155 | 1.334 | 22.1 | 4/4 | 3.156 |
| CMA-ES optimum [efficiency] | 0.122 | 0.173 | 11.0 | 19.2 | 194 | 5.28 | 41/41 | 3.087 | 0.830 | 20.9 | 4/4 | 3.085 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.955 | 0.978 | 1.054 | 2.795 | 400 |
| balanced | 0.5 | 0.5 | 1.818 | 1.935 | 2.079 | 3.795 | 400 |
| budget | 0.0 | 2.0 | 2.816 | 2.958 | 3.131 | 4.795 | 400 |
| efficiency | 2.0 | 0.0 | 2.177 | 2.613 | 3.071 | 4.795 | 400 |
