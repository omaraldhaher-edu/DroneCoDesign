# Co-design results: `cont_big`, race of 10 laps

Design vector: arm_m, prop_m, motor_thrust_n, battery_wh. Fixed: {'motor_thrust_n': 15.3736}.
Objective weights are relative to the fixed baseline flown by the same policy (lap 2.512 s, 1.779 Wh/lap, $211.71).
Reference: the teammates' tuned controller on the baseline: lap 5.754 s, 0.813 Wh/lap, $208.95.

Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.

| design | arm | prop | motor N | battery Wh | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery | MuJoCo laps | MuJoCo lap s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed baseline (catalog rank 7) | 0.105 | 0.127 | 15.4 | 28.9 | 212 | 6.66 | 41/41 | 2.474 | 1.731 | 15.0 | 4/4 | 2.472 |
| best catalog design [speed] (rank 10) | 0.105 | 0.140 | 15.1 | 23.3 | 207 | 6.83 | 41/41 | 2.423 | 1.508 | 13.9 | 4/4 | 2.397 |
| CMA-ES optimum [speed] | 0.095 | 0.135 | 15.4 | 20.4 | 200 | 7.25 | 41/41 | 2.346 | 1.572 | 11.7 | 4/4 | 2.323 |

## Optimizer

| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| speed | 0.0 | 0.0 | 0.945 | 0.983 | 0.980 | 1.000 | 400 |
