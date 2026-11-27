# Optimize real simulated gate flights, then replay the winner

The outer optimizer now calls Alan's MuJoCo CPU simulator through
`MujocoTaskEvaluator`. Hardware selection remains one compatible propulsion
pair, one battery and one discrete frame. The original flight catalog has eight
synthetic combinations; `--catalog bench` adds 27 manufacturer-data/estimated-frame
combinations described in [hardware_catalog.md](hardware_catalog.md).
Lap time and gate crossings are measured in MuJoCo;
electrical energy remains an uncalibrated estimate.

## Setup and run

From the `DroneCoDesign` root (the project-local `.venv` is already prepared in
the development checkout):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,sim,reports]'

python -m task2drone.race --method exhaustive --max-evaluations 8 \
  --output runs/my_mujoco_exhaustive

python -m task2drone.race --method evolutionary --population-size 4 \
  --optimizer-seed 7 --max-evaluations 8 --output runs/my_mujoco_evolutionary

python .venv/bin/mjpython -m task2drone.replay runs/my_mujoco_evolutionary/best_flight.json --seconds 60
```

Use a new output directory for each run. `mjpython` is the macOS viewer launcher;
on Linux the interactive viewer uses ordinary `python`. No ROS or MJX/JAX is
needed for these CPU experiments. The existing `sim/render_demo.py` also works
directly from the repository root after its import-path repair.

To validate/reconstruct a saved winner without opening graphics, or to save a
three-camera video:

```sh
python -m task2drone.replay runs/my_mujoco_evolutionary/best_flight.json --check
python -m task2drone.replay runs/my_mujoco_evolutionary/best_flight.json \
  --video runs/my_mujoco_evolutionary/best_flight.mp4 --fps 20
```

The development runs are already available at `runs/mujoco_exhaustive_v2` and
`runs/mujoco_evolutionary_v2`, including a video in the latter directory. Their
generated data/video are gitignored; source and tests remain uncommitted.

The additional `runs/mujoco_budget325_v2` exhaustive study selects the lighter $325 configuration at 5.107702 s; the unrestricted study selects the $350 configuration. This verifies budget handling, with the small performance difference described below.

On this Mac, the explicit `python .venv/bin/mjpython` invocation bypasses an installed-launcher shebang issue caused by spaces in the project path.

## What each evaluation does

1. Resolve and screen catalog hardware using the same builder/evaluation service
   as the mock searches. Additional simulator screening requires 5 mm adjacent
   propeller clearance.
2. Map frame/prop geometry and per-rotor thrust into Alan's `DroneDesign`. The
   exact resolved total mass and diagonal inertia are inserted explicitly into
   MJCF, so the simulator consumes the same physical parameters the optimizer
   recorded. Individual visual geom masses use a proportional approximation;
   aggregate mass/inertia own the dynamics. FRD to forward/left/up conversion
   leaves diagonal inertia unchanged.
3. Fly with Alan's fixed-gain controller at each requested reference pace. The
   default grid is **4–8 seconds in 0.5-second increments**, nine rollouts per
   hardware evaluation. Changing `--min-lap-time-s`, `--max-lap-time-s` and
   `--lap-time-step-s` changes the inner grid; at most 16 reference paces are
   allowed. This is a finite reference-speed search, not learned control or
   continuous time-optimal trajectory optimization.
4. Require ordered crossings **0,1,2,3,4,5,0**. Time and energy are interpolated
   from the first to the second gate-0 crossing, excluding the initial takeoff.
   Crossings use the gate's local lateral/vertical frame and subtract a
   conservative drone clearance radius from the opening. Out-of-order gates,
   physical gate/ground contacts, incomplete laps and time/energy limits fail
   explicitly. Gate and propeller collisions are enabled in evaluated/replayed MJCF.
5. Choose the fastest successful measured lap over the common pace grid. Return
   raw time/estimated energy/mass/cost, signed constraints, failure codes and
   per-rollout diagnostics. Deterministic evaluation retains the seed for audit
   but injects no wind, noise or stochastic disturbances.

The default environment is `alan_figure8_v1`; additional versioned profiles are
`open_figure8_v1`, `technical_figure8_v1` and `restricted_figure8_v1`. Each mission's
path length is measured from that exact reference. Unknown environments and
mismatched lengths are rejected. Backend is now `alan-mujoco-4.0.0-v3`; existing
v2 original synthetic flight artifacts remain supported. Fidelity is
`rigid-body-estimated-energy-v1`. MuJoCo is pinned to 4.0.0 for reproducibility.
The original mock contracts/searches continue to work independently.

## Energy and feasibility

There is no calibrated battery/RPM/voltage model in Alan's original simulator.
For the synthetic fixtures, instantaneous electrical draw is estimated as:

```text
power_w = avionics_power_w
          + propulsion_max_power_w * mean((actual_rotor_thrust / rotor_limit)^1.5)
```

Ratios are clipped to [0,1]; actual filtered motor states drive the estimate.
Lap `energy_wh` is the integral over the measured lap. Full-flight energy and duration stop at the interpolated finish, rather than the end of that physics step. Battery feasibility uses
**all flight energy including startup**, with the mission reserve withheld.
Diagnostics identify `synthetic_actuator_power_estimate_v1`. The power proxy does
not model voltage sag, calibrated efficiencies, RPM, transient overcurrent or
real endurance. Do not report these energy values as validated UAV performance.

The bench catalog instead uses pinned sparse manufacturer static thrust/current
curves, approximate nominal-voltage scaling and piecewise-linear power at each
rotor's actual thrust. Its content-hashed model identity is recorded in
diagnostics/provenance; unknown or mislabeled profiles reject before physics.
See [hardware_catalog.md](hardware_catalog.md) for equations and limitations.

`max_time_s` limits the measured lap; the rollout allows an additional 10 seconds
for takeoff/startup. `--max-wall-time-s` limits one complete hardware evaluation
(default 90 s), separately from simulated flight time. It is checked between
physics steps; it is not a process-level hard kill for a stuck native library.

## Budgets, baselines and saved artifacts

The outer cap counts uncached **hardware evaluator requests**, each containing
the configured pace grid. `physics_rollouts` counts actual new inner rollouts;
warm-cache hits do not add to it. A run separately evaluates:

- Fixed hardware with a fixed 9-second reference.
- The same fixed hardware with the common optimized pace grid.
- Hardware plus pace optimization, through the chosen outer method.

Baseline calls and the one extra winning-flight reproduction rollout are billed
separately in `summary.json`. For a cold exhaustive run over all eight designs
with the default grid, this is 72 search rollouts + 9 fixed-hardware/grid rollouts
+ 1 fixed-reference rollout + 1 winner reproduction = **83 physics rollouts**.
Numerical solver failures mark the full hardware evaluation `failed`, even if a different pace succeeds, so unknown results cannot support an optimality proof. Algorithm comparisons need equal outer caps, settings and cold caches; the tiny
eight-design study primarily validates integration rather than sample efficiency.

Outputs include `run.json`, `problem.json`, `trials.jsonl`, `summary.json`,
`baseline.json`, `fixed_reference_baseline.json`, and the visited `pareto.json`.
If a feasible winner exists, `best_flight.json` contains its exact request,
evaluation result, selected pace and a freshly reproduced trajectory. No feasible
winner means no invented best-flight artifact. Replay checks identity/settings
and reconstructs the same physics/controller/reference used for scoring.

## Executed integration results

Exhaustive search and evolutionary search (seed 7, population 4) each evaluated
all eight configurations under the same default settings and selected:

```text
pair_5in + battery_long + frame_compact
mass: 0.72 kg; synthetic cost: $350
measured lap: 5.100211 s; reference pace: 5 s
estimated lap energy: 0.381637 Wh
```

| Comparison | Measured lap | Estimated lap energy |
| --- | ---: | ---: |
| Fixed hardware, fixed 9 s reference | 9.034193 s | 0.182856 Wh |
| Fixed hardware, optimized reference grid | 5.107702 s | 0.292622 Wh |
| Hardware + optimized reference grid | 5.100211 s | 0.381637 Wh |

The hardware-only improvement over the equally pace-optimized baseline is about
**0.15%**, accompanied by higher estimated energy/cost/mass. Most of the speedup
over the initial demo comes from reference-speed tuning. This is not evidence of
a large general co-design advantage; a measured catalog, better inner solver,
more demanding missions and independent validation are still needed.

The integration also found an upstream model issue: gate yaw was supplied in
radians while MuJoCo's default MJCF angle unit was degrees. The shared builder
now declares `angle="radian"`, with a regression test checking physical gate
orientation against the scoring geometry.

## What remains to meet the project goals

Use the checklist in `master_goal.md`. The next research work is calibrated
motor/prop/battery/drag data, a stronger or optimized inner behavior model,
multiple tasks/budgets with fair seeded evaluation, validated Pareto tradeoffs,
and a reproducible course report. Hardware fabrication or sim-to-real validation
is an extension unless the unavailable original course proposal requires it.

Independent review fixes are covered by regression tests for finish-energy cutoffs, propeller contacts, numerical failures, contradictory replay metadata, runtime versions, optional dependencies and Linux rendering setup. The backend tag was advanced to v2 so pre-fix cache entries and replay files cannot be silently reused. Precise video frame pacing at 30 FPS remains a minor deferred issue (about 2% playback-speed error); simulated lap timing is unaffected and the provided video uses 20 FPS.

Verification: `.venv/bin/python -m pytest -q` completed with **110 passed**. With NumPy intentionally unavailable, all **86 core tests passed**, with 3 optional simulator test modules skipped. An offline-built package constructed and stepped MuJoCo outside the checkout; replay validation, compileall and git diff checks passed.
