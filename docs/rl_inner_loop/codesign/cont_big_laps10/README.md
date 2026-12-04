# Co-design results: `cont_big`, race of 10 laps

Design vector: arm [m], prop diameter [m], motor max thrust per unit [N], battery [Wh] (6S).
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.512 s, 1.779 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.474 | 1.731 | 15.0 | 4/4 | 2.472 |
| best catalog design [speed] (rank 10) = best catalog design [balanced] (rank 10) = best catalog design [budget] (rank 10) = best catalog design [efficiency] (rank 10) | 0.105 | 0.140 | 15.1 | 23.3 | 207 | 6.83 | 41/41 | 2.423 | 1.508 | 13.9 | 4/4 | 2.397 |
| CMA-ES optimum [speed] | 0.116 | 0.146 | 21.3 | 29.4 | 257 | 8.22 | 38/41 | 2.232 | 2.148 | 12.3 | 4/4 | 2.227 |
| CMA-ES optimum [balanced] | 0.096 | 0.135 | 11.9 | 15.0 | 177 | 6.26 | 41/41 | 2.541 | 1.164 | 11.6 | 4/4 | 2.522 |
| CMA-ES optimum [budget] | 0.095 | 0.119 | 11.0 | 15.0 | 171 | 5.88 | 41/41 | 2.637 | 1.216 | 11.1 | 4/4 | 2.625 |
| CMA-ES optimum [efficiency] | 0.130 | 0.184 | 11.0 | 15.4 | 198 | 5.34 | 38/41 | 2.819 | 0.806 | 17.2 | 4/4 | 2.808 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.908 | 0.928 | 0.980 | 1.000 | 400 |
| balanced | 0.5 | 0.5 | 1.774 | 1.832 | 1.901 | 2.000 | 400 |
| budget | 0.0 | 2.0 | 2.671 | 2.893 | 2.937 | 3.000 | 400 |
| efficiency | 2.0 | 0.0 | 2.061 | 2.215 | 2.708 | 3.000 | 400 |
