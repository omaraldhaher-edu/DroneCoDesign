# Co-design results: `cond_dr_s1`, race of 10 laps

Design vector: arm [m], prop diameter [m], motor max thrust per unit [N], battery [Wh] (6S).
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.873 s, 1.630 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.830 | 1.596 | 16.3 | 4/4 | 2.826 |
| best catalog design [speed] (rank 12) | 0.120 | 0.127 | 15.4 | 23.3 | 220 | 6.69 | 41/41 | 2.823 | 1.550 | 13.5 | 4/4 | 2.810 |
| CMA-ES optimum [speed] | 0.117 | 0.156 | 18.0 | 23.9 | 235 | 7.55 | 41/41 | 2.754 | 1.405 | 15.3 | 4/4 | 2.741 |
| best catalog design [balanced] (rank 10) = best catalog design [budget] (rank 10) | 0.105 | 0.140 | 15.1 | 23.3 | 207 | 6.83 | 41/41 | 2.822 | 1.393 | 15.1 | 4/4 | 2.814 |
| CMA-ES optimum [balanced] | 0.098 | 0.138 | 12.9 | 22.2 | 188 | 6.23 | 41/41 | 2.924 | 1.199 | 16.7 | 4/4 | 2.908 |
| CMA-ES optimum [budget] | 0.095 | 0.133 | 12.5 | 24.7 | 184 | 5.99 | 40/41 | 2.965 | 1.211 | 18.4 | 4/4 | 2.959 |
| best catalog design [efficiency] (rank 14) | 0.120 | 0.140 | 15.1 | 23.3 | 219 | 6.59 | 41/41 | 2.847 | 1.382 | 15.2 | 4/4 | 2.836 |
| CMA-ES optimum [efficiency] | 0.105 | 0.146 | 12.6 | 26.1 | 194 | 5.84 | 41/41 | 2.986 | 1.155 | 20.3 | 4/4 | 2.974 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.966 | 0.981 | 0.997 | 1.000 | 400 |
| balanced | 0.5 | 0.5 | 1.844 | 1.944 | 1.922 | 2.000 | 400 |
| budget | 0.0 | 2.0 | 2.788 | 2.985 | 2.955 | 3.000 | 400 |
| efficiency | 2.0 | 0.0 | 2.514 | 2.601 | 2.728 | 3.000 | 400 |
