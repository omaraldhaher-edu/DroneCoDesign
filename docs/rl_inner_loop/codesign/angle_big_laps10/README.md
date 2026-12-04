# Co-design results: `angle_big`, race of 10 laps

Design vector: arm_m, arm_angle_deg, prop_m, motor_thrust_n, battery_wh.
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.529 s, 1.708 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | angle ° | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 45.0 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 38/41 | 2.482 | 1.681 | 15.5 | 3/4 | 2.485 |
| best catalog design [speed] (rank 11) | 0.120 | 45.0 | 0.127 | 15.4 | 28.9 | 223 | 6.43 | 40/41 | 2.546 | 1.700 | 15.3 | 4/4 | 2.533 |
| CMA-ES optimum [speed] | 0.118 | 46.0 | 0.161 | 21.6 | 35.1 | 263 | 7.98 | 41/41 | 2.293 | 1.966 | 16.1 | 4/4 | 2.300 |
| best catalog design [balanced] (rank 10) = best catalog design [efficiency] (rank 10) | 0.105 | 45.0 | 0.140 | 15.1 | 23.3 | 207 | 6.83 | 39/41 | 2.437 | 1.440 | 14.6 | 4/4 | 2.451 |
| CMA-ES optimum [balanced] | 0.112 | 46.9 | 0.146 | 11.0 | 15.0 | 183 | 5.62 | 38/41 | 2.720 | 0.967 | 14.0 | 4/4 | 2.725 |
| CMA-ES optimum [efficiency] | 0.126 | 42.9 | 0.167 | 11.1 | 15.0 | 195 | 5.43 | 41/41 | 2.786 | 0.869 | 15.6 | 4/4 | 2.758 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.915 | 0.920 | 1.023 | 1.409 | 400 |
| balanced | 0.5 | 0.5 | 1.814 | 1.901 | 2.014 | 2.409 | 400 |
| efficiency | 2.0 | 0.0 | 2.157 | 2.305 | 2.823 | 3.409 | 400 |
