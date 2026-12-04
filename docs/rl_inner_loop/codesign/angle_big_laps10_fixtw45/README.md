# Co-design results: `angle_big`, race of 10 laps

Design vector: arm_m, arm_angle_deg, prop_m, motor_thrust_n, battery_wh. Fixed: {'arm_angle_deg': 45.0}. Motor thrust solved for thrust-to-weight 6.656.
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.529 s, 1.708 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | angle ° | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 45.0 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 38/41 | 2.482 | 1.681 | 15.5 | 3/4 | 2.485 |
| best catalog design [speed] (rank 11) | 0.120 | 45.0 | 0.127 | 15.4 | 28.9 | 223 | 6.43 | 40/41 | 2.546 | 1.700 | 15.3 | 4/4 | 2.533 |
| CMA-ES optimum [speed] | 0.095 | 45.0 | 0.128 | 18.7 | 55.0 | 237 | 6.66 | 40/41 | 2.460 | 2.260 | 21.9 | 4/4 | 2.432 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.984 | 0.991 | 1.023 | 1.409 | 400 |
