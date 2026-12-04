# Co-design results: `angle_big_s1`, race of 20 laps

Design vector: arm_m, arm_angle_deg, prop_m, motor_thrust_n, battery_wh.
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.516 s, 1.774 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | angle ° | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 45.0 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 38/41 | 2.493 | 1.733 | 15.0 | 4/4 | 2.494 |
| best catalog design [speed] (rank 19) | 0.150 | 45.0 | 0.178 | 20.1 | 48.8 | 285 | 6.59 | 41/41 | 2.547 | 1.799 | 24.4 | 4/4 | 2.542 |
| CMA-ES optimum [speed] | 0.120 | 45.4 | 0.166 | 22.0 | 47.6 | 273 | 7.48 | 41/41 | 2.350 | 2.051 | 20.9 | 4/4 | 2.338 |
| best catalog design [balanced] (rank 1) = best catalog design [efficiency] (rank 1) | 0.120 | 45.0 | 0.140 | 15.1 | 48.8 | 231 | 5.57 | 41/41 | 2.742 | 1.669 | 26.3 | 4/4 | 2.702 |
| CMA-ES optimum [balanced] | 0.108 | 45.1 | 0.149 | 11.0 | 23.3 | 184 | 5.31 | 39/41 | 2.768 | 1.009 | 20.8 | 4/4 | 2.774 |
| CMA-ES optimum [efficiency] | 0.135 | 45.2 | 0.170 | 11.1 | 28.9 | 209 | 4.81 | 41/41 | 2.994 | 0.945 | 27.5 | 4/4 | 2.984 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.949 | 1.021 | 1.029 | 4.090 | 400 |
| balanced | 0.5 | 0.5 | 1.857 | 1.978 | 2.135 | 5.090 | 400 |
| efficiency | 2.0 | 0.0 | 2.301 | 2.442 | 3.033 | 6.090 | 400 |
