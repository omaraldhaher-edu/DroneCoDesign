# Co-design results: `cont_s0`, race of 20 laps

Design vector: arm [m], prop diameter [m], motor max thrust per unit [N], battery [Wh] (6S).
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.853 s, 1.614 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.800 | 1.585 | 16.4 | 4/4 | 2.802 |
| best catalog design [speed] (rank 4) | 0.105 | 0.127 | 15.4 | 48.8 | 221 | 5.83 | 41/41 | 2.960 | 1.748 | 25.1 | 4/4 | 2.946 |
| CMA-ES optimum [speed] | 0.128 | 0.149 | 21.8 | 47.9 | 278 | 7.31 | 41/41 | 2.731 | 1.991 | 21.6 | 4/4 | 2.721 |
| best catalog design [balanced] (rank 6) = best catalog design [budget] (rank 6) = best catalog design [efficiency] (rank 6) | 0.105 | 0.140 | 15.1 | 48.8 | 219 | 5.74 | 41/41 | 2.973 | 1.557 | 28.2 | 4/4 | 2.968 |
| CMA-ES optimum [balanced] | 0.102 | 0.134 | 12.4 | 27.8 | 191 | 5.72 | 41/41 | 2.949 | 1.193 | 21.0 | 4/4 | 2.947 |
| CMA-ES optimum [budget] | 0.095 | 0.134 | 12.4 | 27.0 | 185 | 5.87 | 41/41 | 2.911 | 1.182 | 20.6 | 4/4 | 2.902 |
| CMA-ES optimum [efficiency] | 0.111 | 0.154 | 11.5 | 21.0 | 189 | 5.54 | 41/41 | 3.001 | 0.922 | 20.5 | 4/4 | 2.997 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.970 | 0.963 | 1.053 | 2.952 | 400 |
| balanced | 0.5 | 0.5 | 1.880 | 1.934 | 2.069 | 3.952 | 400 |
| budget | 0.0 | 2.0 | 2.782 | 2.984 | 3.129 | 4.952 | 400 |
| efficiency | 2.0 | 0.0 | 2.236 | 2.627 | 3.033 | 4.952 | 400 |
