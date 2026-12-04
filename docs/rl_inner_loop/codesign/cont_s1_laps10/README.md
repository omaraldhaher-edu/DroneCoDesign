# Co-design results: `cont_s1`, race of 10 laps

Design vector: arm [m], prop diameter [m], motor max thrust per unit [N], battery [Wh] (6S).
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.854 s, 1.583 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.829 | 1.540 | 16.9 | 4/4 | 2.814 |
| best catalog design [speed] (rank 12) | 0.120 | 0.127 | 15.4 | 23.3 | 220 | 6.69 | 41/41 | 2.778 | 1.546 | 13.6 | 4/4 | 2.771 |
| CMA-ES optimum [speed] | 0.133 | 0.141 | 21.8 | 31.2 | 274 | 7.98 | 41/41 | 2.637 | 2.089 | 13.5 | 4/4 | 2.629 |
| best catalog design [balanced] (rank 10) = best catalog design [budget] (rank 10) = best catalog design [efficiency] (rank 10) | 0.105 | 0.140 | 15.1 | 23.3 | 207 | 6.83 | 41/41 | 2.785 | 1.328 | 15.8 | 4/4 | 2.773 |
| CMA-ES optimum [balanced] | 0.112 | 0.158 | 11.0 | 15.0 | 184 | 5.61 | 40/41 | 3.013 | 0.861 | 15.7 | 4/4 | 3.017 |
| CMA-ES optimum [budget] | 0.095 | 0.124 | 11.0 | 15.0 | 171 | 5.88 | 41/41 | 2.951 | 1.060 | 12.8 | 4/4 | 2.944 |
| CMA-ES optimum [efficiency] | 0.122 | 0.173 | 11.0 | 15.2 | 192 | 5.44 | 41/41 | 3.061 | 0.804 | 17.0 | 4/4 | 3.058 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.935 | 0.946 | 0.989 | 1.000 | 400 |
| balanced | 0.5 | 0.5 | 1.784 | 1.834 | 1.914 | 2.000 | 400 |
| budget | 0.0 | 2.0 | 2.663 | 2.870 | 2.950 | 3.000 | 400 |
| efficiency | 2.0 | 0.0 | 2.138 | 2.288 | 2.722 | 3.000 | 400 |
