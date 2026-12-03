# Co-design results: `cont_long`, race of 10 laps

Design vector: arm [m], prop diameter [m], motor max thrust per unit [N], battery [Wh] (6S).
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.801 s, 1.807 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.772 | 1.787 | 14.5 | 4/4 | 2.770 |
| best catalog design [speed] (rank 8) | 0.105 | 0.127 | 15.4 | 23.3 | 209 | 6.93 | 41/41 | 2.732 | 1.740 | 12.1 | 4/4 | 2.734 |
| CMA-ES optimum [speed] | 0.095 | 0.111 | 22.0 | 39.0 | 250 | 8.26 | 41/41 | 2.503 | 3.125 | 11.2 | 4/4 | 2.501 |
| best catalog design [balanced] (rank 10) = best catalog design [budget] (rank 10) = best catalog design [efficiency] (rank 10) | 0.105 | 0.140 | 15.1 | 23.3 | 207 | 6.83 | 41/41 | 2.750 | 1.547 | 13.6 | 4/4 | 2.746 |
| CMA-ES optimum [balanced] | 0.100 | 0.141 | 11.0 | 15.0 | 174 | 5.80 | 41/41 | 2.923 | 1.008 | 13.4 | 4/4 | 2.905 |
| CMA-ES optimum [budget] | 0.095 | 0.129 | 11.0 | 15.0 | 171 | 5.88 | 41/41 | 2.917 | 1.101 | 12.3 | 4/4 | 2.906 |
| CMA-ES optimum [efficiency] | 0.131 | 0.183 | 11.0 | 15.1 | 198 | 5.33 | 37/41 | 3.132 | 0.791 | 17.2 | 4/4 | 3.117 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.904 | 0.931 | 0.989 | 1.000 | 400 |
| balanced | 0.5 | 0.5 | 1.750 | 1.832 | 1.916 | 2.000 | 400 |
| budget | 0.0 | 2.0 | 2.663 | 2.861 | 2.950 | 3.000 | 400 |
| efficiency | 2.0 | 0.0 | 2.027 | 2.144 | 2.730 | 3.000 | 400 |
