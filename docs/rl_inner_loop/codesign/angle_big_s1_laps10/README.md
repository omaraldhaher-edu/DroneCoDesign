# Co-design results: `angle_big_s1`, race of 10 laps

Design vector: arm_m, arm_angle_deg, prop_m, motor_thrust_n, battery_wh.
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.516 s, 1.774 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | angle ° | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 45.0 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 38/41 | 2.493 | 1.733 | 15.0 | 4/4 | 2.494 |
| best catalog design [speed] (rank 20) | 0.150 | 45.0 | 0.178 | 20.1 | 28.9 | 275 | 7.38 | 41/41 | 2.411 | 1.669 | 15.6 | 4/4 | 2.408 |
| CMA-ES optimum [speed] | 0.104 | 42.8 | 0.133 | 22.0 | 35.1 | 254 | 8.32 | 41/41 | 2.258 | 2.400 | 13.1 | 4/4 | 2.256 |
| best catalog design [balanced] (rank 10) = best catalog design [efficiency] (rank 10) | 0.105 | 45.0 | 0.140 | 15.1 | 23.3 | 207 | 6.83 | 41/41 | 2.446 | 1.493 | 14.0 | 4/4 | 2.435 |
| CMA-ES optimum [balanced] | 0.109 | 44.7 | 0.150 | 11.4 | 15.1 | 184 | 5.81 | 41/41 | 2.666 | 1.011 | 13.4 | 4/4 | 2.679 |
| CMA-ES optimum [efficiency] | 0.135 | 44.9 | 0.189 | 11.0 | 15.6 | 202 | 5.25 | 41/41 | 2.844 | 0.802 | 17.5 | 4/4 | 2.846 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.902 | 0.918 | 0.972 | 1.409 | 400 |
| balanced | 0.5 | 0.5 | 1.803 | 1.903 | 1.907 | 2.409 | 400 |
| efficiency | 2.0 | 0.0 | 2.079 | 2.302 | 2.718 | 3.409 | 400 |
