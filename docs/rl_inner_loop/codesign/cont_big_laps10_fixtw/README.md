# Co-design results: `cont_big`, race of 10 laps

Design vector: arm_m, prop_m, motor_thrust_n, battery_wh. Motor thrust solved for thrust-to-weight 6.656.
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.512 s, 1.779 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.474 | 1.731 | 15.0 | 4/4 | 2.472 |
| best catalog design [speed] (rank 10) | 0.105 | 0.140 | 15.1 | 23.3 | 207 | 6.83 | 41/41 | 2.423 | 1.508 | 13.9 | 4/4 | 2.397 |
| CMA-ES optimum [speed] | 0.113 | 0.146 | 14.9 | 23.1 | 212 | 6.66 | 41/41 | 2.438 | 1.439 | 14.5 | 4/4 | 2.433 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.985 | 0.987 | 0.980 | 1.000 | 400 |
