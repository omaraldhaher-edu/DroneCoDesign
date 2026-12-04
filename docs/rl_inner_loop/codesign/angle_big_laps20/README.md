# Co-design results: `angle_big`, race of 20 laps

Design vector: arm_m, arm_angle_deg, prop_m, motor_thrust_n, battery_wh.
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.529 s, 1.708 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | angle ° | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 45.0 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 38/41 | 2.482 | 1.681 | 15.5 | 3/4 | 2.485 |
| best catalog design [speed] (rank 19) | 0.150 | 45.0 | 0.178 | 20.1 | 48.8 | 285 | 6.59 | 39/41 | 2.563 | 1.738 | 25.3 | 4/4 | 2.549 |
| CMA-ES optimum [speed] | 0.109 | 43.8 | 0.151 | 21.8 | 52.7 | 266 | 7.36 | 39/41 | 2.366 | 2.238 | 21.2 | 4/4 | 2.347 |
| best catalog design [balanced] (rank 6) = best catalog design [efficiency] (rank 6) | 0.105 | 45.0 | 0.140 | 15.1 | 48.8 | 219 | 5.74 | 37/41 | 2.708 | 1.629 | 27.0 | 4/4 | 2.658 |
| CMA-ES optimum [balanced] | 0.114 | 41.5 | 0.146 | 11.4 | 27.8 | 194 | 5.18 | 39/41 | 2.814 | 1.072 | 23.3 | 4/4 | 2.809 |
| CMA-ES optimum [efficiency] | 0.159 | 42.0 | 0.188 | 11.4 | 29.1 | 229 | 4.63 | 35/41 | 3.167 | 0.886 | 29.6 | 4/4 | 3.082 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.948 | 0.986 | 1.025 | 3.807 | 400 |
| balanced | 0.5 | 0.5 | 1.913 | 1.974 | 2.085 | 4.807 | 400 |
| efficiency | 2.0 | 0.0 | 2.419 | 2.473 | 3.014 | 5.807 | 400 |
