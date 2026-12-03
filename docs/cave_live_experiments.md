# Live onboard cave co-design in MuJoCo

This experiment closes the single-drone sensor and control loop specified by [master_goal.md](../master_goal.md). A new evaluator preserves the existing hardware-search API and scores completion using native MuJoCo dynamics and contact. Each flight begins at the cave entry with an unknown occupancy array. The onboard code receives measured ranges, time-delayed bearings or confirmation, and an estimate obtained by integrating the simulated velocity and attitude sensor readings.

## Environment and observation boundary

The procedural cave has a high entry chamber, oblique bends, branching tunnels, an offset dead end and a sloping shaft into a lower maze chamber. The shaft's marker sits more than three metres below the entry. The truth surface is a 0.40 m voxel shell used to generate MuJoCo collision boxes. A seed perturbs tunnel centerlines and radius. The bright and dark branch tasks use the same corresponding geometry seeds. The dark shaft changes both geometry and the required vertical maneuver relative to the flat branch.

MuJoCo `mj_multiRay` supplies simulated range readings against the collision geometry. [MuJoCo ray casting API](https://mujoco.readthedocs.io/en/latest/APIreference/APIfunctions.html#ray-casting). The fixed D455 depth stream has a downward view. The reduced 3D lidar simulates an elevation fan with down-biased sampling. The 2D scanner uses tilt compensation and extrudes its measurement band around the entry flight plane, where it also restricts its motion. Range noise and invalid readings use a common seeded protocol. Terrain reflectivity controls dropout. Installed compute changes the time when those frames become available to the planner as well as the installed cost, mass and power. The imager model uses field of view, native occlusion, illumination, noisy bearing and an angular-size confirmation proxy. Its bearing packet contains no range or marker coordinates. Fixed RGB recognition is disabled below 1 lux by this model. The active depth stream retains metric range in darkness. This is sampled geometric sensing and a modeled recognition signal. The lit FPV and route projections are for review.

The velocity estimate integrates a simulated body velocimeter and measured attitude with a small seed-dependent bias. Attitude and rate sensing are idealized in this fidelity. There is no pose reset or truth-map update during flight. MuJoCo truth pose is used to cast measurements at the true pose and to score time, collisions and return. The entry pose is supplied as the origin for odometry and return. The planner also knows the workspace bounds. Estimated position and speed trigger the terminal stop. A truth-only check scores the stopped pose.

## Continuous exploration and return

Planning samples real-valued positions in metres from the estimated pose. The score favors a visible free corridor, distance, novelty, nearby unknown cells and a recent target bearing when available. There is no A* waypoint grid or preset target path. Occupancy cells store range evidence and block unsafe spline proposals. The planner rejects unknown or occupied space when certifying the swept reference envelope. It can issue more than one intermediate point per leg and uses the prior C2 quintic smoother, with dynamic speed and acceleration limits. Planning happens at settled viewpoints while range acquisition continues throughout each leg. Exploration can revisit previously reached viewpoints. After image confirmation, the return planner tries a certified connection to earlier breadcrumbs and samples bridges if a direct connection blocks. Native contact and the energy reserve remain hard flight limits.

The archive records actual rotor-driven flight pose, estimated position, commanded positions, Bézier controls and delayed sensor readings. The route plot draws the continuous command and actual flight. The FPV panel follows the simulated body camera, lit for visibility. The adjacent sensor view draws the measured returns that fed the occupancy map. Archived replay is only a display mode for a flight already controlled online.

## Study protocol

The study exhaustively checks three motor/propeller pairs × three batteries × three frames × six sensor bundles × two compute tiers, for 324 combinations per condition. Static rejection covers incompatible builds, power, cost, mass, thrust and modeled sensing feasibility. A dark design without thermal can be rejected by the explicitly assumed light threshold. Each admitted design tries both complete behavior settings (speed, horizon and controller position gain) on both common pairs of layout and observation seeds. A single behavior must finish 2/2 to rank. Ranking uses mean mission time followed by estimated energy, cost and stable index. Smaller caps filter the same outcomes. The fixed baseline is the 2207 1900 KV / DAL5046, 1300 mAh, 5-inch depth-plus-thermal build with lightweight compute. It receives the same behavior budget.

Four new layout/noise pairs test the frozen selected builds. These seeds perturb the tested topology, not an entirely new cave family. Algorithm comparisons replay exhaustive, evolutionary and random searches against the same native outcome table with 36 logical evaluator calls, adding zero physics flights. This is a finite catalog search with bounded behavior tuning. It cannot establish convergence of trajectory, gain or sensor design in continuous parameter space.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m task2drone.cave_live_study \
  --output runs/my_live_cave --workers 8
.venv/bin/python -m task2drone.cave_live_report runs/my_live_cave \
  --case shaft_dark --budget 1250 --split training --video
```

Use a graphics-enabled session for video. Commanded routes and pose histories can be inspected from the compressed trace without graphics. The current study preserves prior cave studies separately and archives candidate-level stage and failure codes, per-seed flights, chosen plans, budget winners and reserved outcomes. See [future fleet experiments](multi_drone_experiment_protocol.md) for cooperative transport and scouting.

## Review and versioning

The first complete native sweep is preserved in `results/cave_live_v1` with
its generating source snapshot. Review moved the truth return check entirely
after the estimated stop, added energy and cost as exact time tie breakers,
and made solver failures explicit and resumable. The reviewed experiment
is `results/cave_live_v2`. Compare across versions using the same case, hardware
index, behavior, layout seed and observation seed. The training and reserved
totals should be debited separately. Use this command for the source, outcome,
rank and seed checks on the reviewed archive:

```sh
.venv/bin/python -m task2drone.cave_live_audit results/cave_live_v2
```

A separately budgeted evolutionary run can evaluate new candidates by running
the actual native evaluator, with a trial journal for each request:

```sh
.venv/bin/python -m task2drone.cave_live_search --case shaft_dark \
  --budget 1250 --evaluations 36 --seed 2 --output runs/live_evolution
```

The logical call cap includes some zero-flight static checks. The outer-loop
algorithm comparison in the exhaustive archive uses frozen table lookups.

## Reviewed native outcomes

All **972 candidate evaluations** completed. The reviewed exhaustive study ran **1,920 native training flights** and **48 reserved flights**. The first complete version is archived separately. The paired audit compares 1,920 native training flights between the versions and found 0 differences in the recorded time, energy, success, failure or leg count.

| Condition | Tested cap | Feasible builds | Best actual cost | Bundle / compute | Mean training time | Estimated energy | Reserved |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Bright branch | $450 | 16 | $408.95 | lidar 2d / lightweight | 39.96 s | 1.87 Wh | 4/4 |
| Bright branch | $800 | 78 | $612.95 | lidar 2d thermal / lightweight | 29.18 s | 1.39 Wh | 4/4 |
| Bright branch | $1,250 | 161 | $1,194.95 | lidar 3d thermal / lightweight | 27.79 s | 1.74 Wh | 4/4 |
| Bright branch | $1,600 | 173 | $1,369.95 | lidar 3d thermal / fast | 26.98 s | 1.90 Wh | 4/4 |
| Dark branch | $450 | 0 | — | — | — | — | — |
| Dark branch | $800 | 26 | $612.95 | lidar 2d thermal / lightweight | 29.18 s | 1.39 Wh | 4/4 |
| Dark branch | $1,250 | 73 | $1,194.95 | lidar 3d thermal / lightweight | 27.79 s | 1.74 Wh | 4/4 |
| Dark branch | $1,600 | 85 | $1,369.95 | lidar 3d thermal / fast | 26.98 s | 1.90 Wh | 4/4 |
| Dark shaft | $450 | 0 | — | — | — | — | — |
| Dark shaft | $800 | 0 | — | — | — | — | — |
| Dark shaft | $1,250 | 33 | $932.95 | depth thermal / lightweight | 39.97 s | 2.09 Wh | 3/4 |
| Dark shaft | $1,600 | 45 | $1,354.95 | lidar 3d thermal / fast | 39.20 s | 2.88 Wh | 3/4 |

Reserved samples are four perturbed layouts and noise streams per frozen plan. A repeated budget winner reuses those runs. Below each cap, static screens and failed flights remain in the archive. A higher cap can reduce training time with a different failure profile.

- Fixed depth and thermal build, bright branch: 46.52 s and 2.49 Wh on both training completions. Frozen reserved completions 3/4.
- Fixed depth and thermal build, dark branch: 46.52 s and 2.49 Wh on both training completions. Frozen reserved completions 3/4.
- Fixed depth and thermal build, dark shaft: 39.97 s and 2.15 Wh on both training completions. Frozen reserved completions 3/4.

![Native cost-cap results](../results/cave_live_v2/budget_results.png)

![Continuous shaft route](../results/cave_live_v2/shaft_dark_1250_training_route.png)

[Full body-camera and delivered range replay](../results/cave_live_v2/shaft_dark_1250_training.mp4).

The separate live evolutionary search at a $1,250 cap tried 54 proposals, used 36 evaluator calls and launched 96 fresh MuJoCo flights. The best design averaged 39.97 s on its two training completions. [Raw search ledger](../results/cave_live_evolution_v2/summary.json).
