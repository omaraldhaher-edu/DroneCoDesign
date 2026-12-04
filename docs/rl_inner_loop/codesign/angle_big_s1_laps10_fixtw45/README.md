# Co-design results: `angle_big_s1`, race of 10 laps

Design vector: arm_m, arm_angle_deg, prop_m, motor_thrust_n, battery_wh. Fixed: {'arm_angle_deg': 45.0}. Motor thrust solved for thrust-to-weight 6.656.
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.516 s, 1.774 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | angle ° | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 45.0 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 38/41 | 2.493 | 1.733 | 15.0 | 4/4 | 2.494 |
| best catalog design [speed] (rank 20) | 0.150 | 45.0 | 0.178 | 20.1 | 28.9 | 275 | 7.38 | 41/41 | 2.411 | 1.669 | 15.6 | 4/4 | 2.408 |
| CMA-ES optimum [speed] | 0.096 | 45.0 | 0.111 | 14.8 | 27.9 | 201 | 6.66 | 39/41 | 2.469 | 1.857 | 13.5 | 4/4 | 2.447 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.986 | 0.991 | 0.972 | 1.409 | 400 |
