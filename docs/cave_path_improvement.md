# Better native cave flight paths

The poor motion had two causes: the measured-map planner emits grid-aligned
routes, and native replay braked to a full stop at every saved point. The nine
selected routes contain 15–47 points, including centimetre-scale target-approach
steps. Each segment cost at least 1.2 seconds. That made the drone hesitate,
accelerate and brake repeatedly through otherwise open space.

Following `master_goal.md`, this repair improves the inner execution adapter
without changing the outer hardware contract. The branch was first
fast-forwarded to Isk-101's `feed72e` reliability study. Its six raw evidence
files match the original manifest byte counts and SHA-256 hashes. The study
and all prior cave results remain intact.

## What changed

The current native default simplifies the saved route within a 0.35 m tolerance
and its **recorded measured-free corridor**, then constructs quintic Bezier
segments with shared waypoint velocities and continuous acceleration (C2).
Inspection poses, large reversals, entry and return remain anchors; inspection
and turnaround points remain stops. Unknown cells and exterior space block new
geometry. Recursive convex-hull bounds certify the swept reference sphere,
rather than claiming clearance from a few sampled points. If a new curve cannot
be certified, the original straight geometry is retained. Nine such straight
segments across three winners lack a complete measured-free certificate;
their nominal native flights are checked against the full rock collision model.
Reference certification is not a guarantee for disturbed tracking error.

Reference speed is bounded at 0.90 m/s and acceleration at 1.20 m/s². The old
limits were 0.50 m/s and 1.50 m/s², with a full stop and minimum duration at
every point. Both shape and timing change in this comparison; the speedup
cannot be attributed to smoothing alone. This is conservative execution of
an acquired route, not a minimum-time trajectory solution.

The first attempt also exposed a controller defect at the new speed: the
racing heading policy abruptly changed yaw when horizontal speed crossed
0.5 m/s. At tight corners it produced up to 1.50 m of transient tracking error,
even though the drone eventually reached the endpoint without rock contact.
Its ten executions and original videos remain in
`results/cave_path_development_v1`. They are development evidence, not the
recommended flight. The repaired mode limits heading changes to **1 rad/s**
and rejects any native flight whose midflight tracking error exceeds **5 cm**.
The historic racing/legacy heading behavior remains the default for other
adapters, so earlier results retain a reproducible control.

Final review reproduced and fixed four additional edge cases: duplicate-masked
turnarounds, lower-face voxel tangency, neighboring curves invalidated by late
velocity reductions, and failed flights being omitted or treated as speedups.
Regressions now preserve ordered excursions, include closed boundary contacts,
finish clearance fallback to a stable state, and retain failures with null
performance improvements and explicit chart annotations. V2 results remain
archived with exact pre-review trajectory/study/report source snapshots. Seven
references are unchanged; two retain extra turnaround anchors in reviewed V3.

## Paired native results

All **nine** final executions complete without contact. Maximum tracking error
across them is **8.36 mm**. Native time falls **39.1–51.5%**, estimated electrical
energy **39.0–51.4%**. One new legacy-control execution reproduces archived time,
energy, reference duration, endpoint error and maximum tracking error exactly.

| Saved task / budget | Before (s) | After (s) | Estimated energy (Wh) | New max tracking (mm) |
|---|---:|---:|---:|---:|
| Dark passage / $1,250 | 46.92 | 26.24 | 3.46 → 1.93 | 3.30 |
| Dark passage / $800 | 46.95 | 26.69 | 2.47 → 1.40 | 4.39 |
| Bright search / $1,250 | 87.07 | 48.26 | 5.19 → 2.88 | 7.37 |
| Bright search / $450 | 98.82 | 48.53 | 5.07 → 2.49 | 3.87 |
| Bright search / $800 | 95.03 | 46.60 | 5.46 → 2.68 | 3.87 |
| Dark search / $1,250 | 87.07 | 48.26 | 5.19 → 2.88 | 7.37 |
| Dark search / $800 | 100.85 | 48.87 | 5.14 → 2.50 | 3.69 |
| Vertical cave / $1,250 | 52.19 | 31.77 | 3.11 → 1.90 | 8.36 |
| Vertical cave / $800 | 52.19 | 31.77 | 2.68 → 1.63 | 8.27 |

The $1,250 dark-search flight reduces time below 0.1 m/s from 29.1% to 6.8%.
These fractions are time-weighted estimates from actual native velocity samples,
including required stops and settling. The paired source hashes, full native
trajectories, limits, timing and energy are in
`results/cave_path_improvement_v3/manifest.json`. Each of the three comparison stages executed
nine smooth flights and one legacy control, for **30 new native executions**
separate from regression-test and diagnostic runs. Two videos were rendered in
each initial stage. The reviewed V3 stage reran all nine flights headlessly;
its two reused V2 videos have exactly identical reference controls, timing and
full native pose samples. The manifest records that equivalence explicitly.

![Paired native time and energy](../results/cave_path_improvement_v3/time_energy.png)

![Route geometry and actual speed](../results/cave_path_improvement_v3/route_speed.png)

Watch the improved [dark search and return](../results/cave_path_improvement_v3/rescue_dark_1250.mp4)
or [vertical cave flight](../results/cave_path_improvement_v3/vault_dark_1250.mp4).
Frames show actual native poses at real simulation time; playback is not sped up.

## Run it

From the repository root, with the existing simulation environment installed:

```sh
# New default: continuous route, smooth heading, native contact and tracking checks.
.venv/bin/python -m task2drone.cave_replay results/cave_v3/rescue_dark/winner_1.json --video runs/smooth_cave.mp4 --output runs/smooth_cave.json
# Explicit reproduction of the original full-stop execution.
.venv/bin/python -m task2drone.cave_replay results/cave_v3/rescue_dark/winner_1.json --trajectory legacy --output runs/legacy_cave.json
# Full paired comparison; output must be a new directory.
.venv/bin/python -m task2drone.cave_path_study --output runs/my_path_comparison --videos
MPLCONFIGDIR=/tmp/drone-mpl .venv/bin/python -m task2drone.cave_path_report runs/my_path_comparison
```

macOS rendering needs a graphics-enabled session. Archived source files are
never overwritten by the comparison command. Old artifacts without a measured
map can still use `--trajectory legacy`.

## Scope and next step

These are paired nominal **state-feedback route executions** after a route has
been acquired. The final measured map certifies post-processing; it is not
available ahead of time to the original explorer. Native heading follows the
route with a slew limit; it does not reproduce the original sensor yaw scans.
No new claim is made about search success, frozen held-out layouts, calibrated
power or hardware superiority. Historical fast-model rankings and the documented
held-out failures remain unchanged.

The next deeper improvement is to connect the same measured-corridor trajectory
logic to online exploration and native sensor/estimator feedback, then repeat
hardware selection with equal tuning budgets and new held-out layouts. That is
the next adapter milestone in `master_goal.md`, beyond this visible flight repair.
