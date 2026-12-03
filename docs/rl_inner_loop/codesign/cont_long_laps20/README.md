# Co-design results: `cont_long`, race of 20 laps

Design vector: arm [m], prop diameter [m], motor max thrust per unit [N], battery [Wh] (6S).
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.801 s, 1.807 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.772 | 1.787 | 14.5 | 4/4 | 2.770 |
| best catalog design [speed] (rank 4) | 0.105 | 0.127 | 15.4 | 48.8 | 221 | 5.83 | 41/41 | 2.871 | 1.898 | 23.2 | 4/4 | 2.869 |
| CMA-ES optimum [speed] | 0.114 | 0.151 | 21.2 | 54.2 | 267 | 7.11 | 40/41 | 2.675 | 2.375 | 20.5 | 4/4 | 2.674 |
| best catalog design [balanced] (rank 6) = best catalog design [budget] (rank 6) = best catalog design [efficiency] (rank 6) | 0.105 | 0.140 | 15.1 | 48.8 | 219 | 5.74 | 41/41 | 2.884 | 1.690 | 26.0 | 4/4 | 2.882 |
| CMA-ES optimum [balanced] | 0.102 | 0.144 | 11.1 | 23.8 | 181 | 5.40 | 41/41 | 2.978 | 1.036 | 20.7 | 4/4 | 2.945 |
| CMA-ES optimum [budget] | 0.098 | 0.128 | 11.0 | 28.1 | 179 | 5.24 | 41/41 | 3.003 | 1.169 | 21.6 | 4/4 | 2.987 |
| CMA-ES optimum [efficiency] | 0.126 | 0.176 | 11.0 | 19.6 | 196 | 5.22 | 41/41 | 3.117 | 0.832 | 21.2 | 4/4 | 3.106 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.964 | 0.991 | 1.035 | 3.813 | 400 |
| balanced | 0.5 | 0.5 | 1.796 | 1.910 | 2.035 | 4.813 | 400 |
| budget | 0.0 | 2.0 | 2.777 | 2.934 | 3.110 | 5.813 | 400 |
| efficiency | 2.0 | 0.0 | 2.071 | 2.336 | 2.954 | 5.813 | 400 |
