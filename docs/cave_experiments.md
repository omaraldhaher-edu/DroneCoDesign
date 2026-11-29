# Cave hardware, sensing and planning co-design

This extension follows `master_goal.md` and the user's explicit request for
low-light cave applications. It is a working simulation baseline with three
tasks: flat passage navigation, a route that requires climbing over rock, and
warm-target search followed by return. Bright and dark search cases use the
same geometry so illumination can be inspected without changing the task.

## Run and inspect

```sh
python -m task2drone.cave_study --workers 3 --plots --output runs/my_cave_suite
python -m task2drone.cave_report runs/my_cave_suite
python -m task2drone.cave_validation --source runs/my_cave_suite --output runs/my_cave_validation
# Open runs/my_cave_suite/inspector.html in a browser.
python -m task2drone.cave_replay runs/my_cave_suite/vault_dark/winner_0.json --verify --output runs/my_native.json
python -m task2drone.cave_replay runs/my_cave_suite/vault_dark/winner_0.json --video runs/my_native.mp4
```

Rendering on macOS may require a graphics-enabled terminal. Headless physics
and scientific plots need no viewer. Choose new output directories to preserve
experiments. `--full` expands the representative 96-design factorial to all 324
combinations; it does not change the sensing/controller protocol.

## What is optimized

The representative experiment varies two compatible propulsion pairs (5- and
7-inch), two battery sizes, two frames, six sensor bundles and two compute tiers.
All sensor and compute choices add installed mass, central inertia, estimated
cost and electrical draw. Each admitted vehicle gets the same four behavior
proposals: two cruise limits and forward or adaptive panoramic scanning. Each
proposal runs on training noise seeds 0, 17 and 29. One shared behavior must
complete all three; its arithmetic mean time ranks feasible hardware. Pose-to-voxel
planning, scan timing, acceleration capability and energy consumption are
evaluated, including failed missions. Frame/sensor/compute assemblies have
reversible composite IDs so the original outer search interface stays intact.

The complete high-budget oracle is generated with actual raycast/surrogate
rollouts. Cost envelopes at $450/$800/$1,250 filter that complete data; no
controller changes depend on the cost ceiling. Exhaustive, random and
evolutionary algorithm comparisons then use the deterministic oracle table
with cold logical caches, 12 unique queries and three optimizer seeds each.
These offline queries incur **no new physics**. They measure search quality on
the executed table, not wall-time speedups or newly executed simulator calls.

Sensor modalities and odometry use separate random streams; recognition is
inactive during navigation. Equal-time winners use the outer core's stable ID
tie break, which can retain an unnecessary thermal module. For example, the
high-budget vault winner ties a $970.95 depth-only assembly exactly. The
`practical_choices.json` file reports the lowest-cost feasible representative
within 20 ms of each optimum, alongside the original selection and its native
verification status. Do not infer usefulness from every installed component.

## Executed v3 results

The final campaign contains **384 candidate trials, 3,456 training rollouts,
nine seed-zero winner reproductions and nine native verifications**. All nine
native routes complete without contact. The 108 algorithm comparisons use only
table lookups and are not additional flights.

| Task | $450 | $800 | $1,250 |
|---|---:|---:|---:|
| Dark passage | No shared 3/3 behavior | 22.61 s · depth / light compute | 21.04 s · 3D lidar / fast compute |
| Vertical cave | No shared 3/3 behavior | 17.54 s · depth / light compute | 17.01 s · depth / fast compute, tied thermal assembly |
| Dark search + return | No shared 3/3 behavior | 55.55 s · 2D lidar + thermal / light compute | 40.20 s · depth + thermal / fast compute |
| Bright search + return | 51.96 s · 2D lidar + fixed RGB | 44.38 s · 2D lidar / fast compute | 40.20 s · depth + thermal / fast compute |

Times are training means in the fast model. All selected batteries are 1300 mAh
in these short missions. Passage winners use the 2207/5-inch platform; the
vertical and higher-budget search winners use the 2807/7-inch platform. The
low-budget bright-search winner is the fixed 2207/5-inch vehicle. Full BOMs,
costs, time ties, raw trials and native metrics are in `results/cave_v3`.

![Task and budget results](../results/cave_v3/task_budget.png)

Fresh validation then froze the hardware and shared behavior and ran layout
seeds **101–108** with observation seeds **1001–1008**, not the development
cases. It contains **148 additional rollouts**: 96 held-out flights, 48 matched
control/stress flights and four thermal-removal ablations.

| Frozen selection | Completions out of 8 |
|---|---:|
| Passage, both budget winners | 8 each |
| Bright search, $450 / $800 / $1,250 | 6 / 6 / 3 |
| Dark search, $800 / $1,250 | 3 / 3 |
| Vertical cave, $800 / $1,250 | 4 / 4 |

The fixed 2D vehicle completes 7/8 passage, 6/8 bright-search and 0/8 dark-search
or vertical cases. New-layout collisions and unobserved routes remain material
failure modes. More expensive, faster training winners do not uniformly improve
held-out completion. This is evidence for the next uncertainty-aware co-design
stage, not a reliable deployment claim. The archive preserves every failure.

![Frozen validation](../results/cave_validation_v3/completion.png)

## Sensor processing and observation boundary

The [sensor catalog](sensor_catalog.md) anchors representative RPLIDAR C1,
MID-360, D455 and Lepton properties to official sources. Prices, mounting,
compute throughput and several observation models are engineering assumptions.

- Unit rays intersect the voxel truth map, with noise and reflectance-dependent
  invalid returns. Processing updates free/occupied evidence only along valid
  measured rays and stops before each measured hit. Repeated observations can
  correct an isolated noisy hit. A no-return sample creates no free-space claim.
- The 2D mapper explicitly extrudes its horizontal free-space observations
  vertically over the vehicle envelope. This assumption can miss overhangs and
  cannot plan a climbing route. MID-360 samples its actual fixed -7° to +52°
  elevation window; D455 samples its finite camera field of view. Active depth
  does not arbitrarily stop working in darkness.
- Warm/visible target recognition produces a bearing and an angular-size
  confirmation signal. Multiple bearings and estimated poses triangulate a
  target hypothesis. Thermal supplies no artificial metric range. The target
  is an idealized 0.30 m marker; this is not thermal image segmentation or a
  model of human rescue detection probabilities.
- Camera panorama acquisition bills eight headings, frame/compute costs and
  **one shared physical yaw sweep** at 1.8 rad/s. Co-mounted sensors share the
  rotation. RGB-only search also pays for its recognition images and rotation.
- A*/frontier exploration consumes the measured map, estimated pose, previous
  observations and a known survey waypoint for navigation tasks. Target truth
  coordinates are available only inside acquisition/scoring. Localization uses
  ideal velocity integration with seeded translational odometry noise; no SLAM
  or learned onboard policy is claimed.

V3 also tracks where recognition images have looked, uses bearing-directed fine
approaches at the elevated marker, and searches a measured-only half-voxel graph
when the coarse return path blocks. The recovery never clears occupied evidence
to invent a route and retains ordinary collision scoring. See
[planner development](cave_navigation_upgrade.md).

The cave has 0.35 m voxels. Opening widths are exact integer voxel counts; even
widths align deterministically to the lower of two center cells. A coarse grid
can reject a physically passable path between voxel centers. Empty results mean
no catalog design/behavior completes this tested model, not physical impossibility.

## Two flight fidelities

Catalog search uses an acceleration-limited, stopped-waypoint point mass with
thrust-dependent acceleration and a bench-informed energy estimate. Scan and
turn time consume hover energy. It is a controlled fast surrogate, not MuJoCo.
Cave missions begin at the entry hover; takeoff and landing are outside this
task boundary. Search returns to that hover, rather than landing.

The archived V3 native verification takes the saved sensor-estimated route and
retimes it to at most 0.50 m/s using full stops. The current default instead
uses C2 continuous segments, measured-corridor simplification, a 0.90 m/s speed
cap and 1.20 m/s² acceleration cap, with 1 rad/s heading slew and required
inspection/turnaround stops. `--trajectory legacy` reproduces the archived
controller and stopped reference. See [the paired path repair](cave_path_improvement.md)
for its separate native results and preserved development failure.
MuJoCo then flies the quad
with exact resolved mass/diagonal inertia, actuators, controller and rock contact
checks. It checks reserve, endpoint position and settling speed. This supports
route tracking and collision feasibility under state feedback; native times
are separate from the fast-model ranking. Sensing does not yet close the native
control loop. Cutaway rendering hides selected rock surfaces visually while
retaining their collision geometry. It is lit for inspection; those rendered
images are not the low-light sensor feed or a photometric reproduction of lux.

## Evidence revisions and next work

Review found panorama accounting, a synthetic lidar elevation assumption and
an even-width rounding defect in the preliminary v1 model. Its source snapshot
and data are retained locally in `runs/cave_preliminary_v1`. Final evidence uses
the corrected v2 backend and environment identity. Three regressions failed
before the corrections and now pass. Do not mix the preliminary and v2 metrics.

V2's first 150-flight validation exposed 0/8 search completions for its winners.
Those layout seeds 1–8 and observation seeds 101–108 became development cases
for V3. V2 and its generating snapshot remain in `results/cave_v2`; do not pool
that development data with the fresh V3 test split. Separate stress checks include a matched seed-501 control, an
exact 0.70 m opening, low reflectance and greater odometry noise. Thermal-removal
ablations rebuild the actual installed mass/power/cost while freezing behavior.
Eight limited procedural cases do not establish calibrated deployment success.

```sh
python -m task2drone.suite_audit --cave-only
python -m task2drone.suite_audit
# After staging evidence for publication:
python -m task2drone.suite_audit --git-index
```

The first command recomputes training summaries and offline searches. The suite
inventory verifies exact file bytes; sealing also independently reconciles all
frozen selections, reserved pairs, matched stress cases and ablations. Browser
automation was unavailable during packaging; the inspector's JavaScript was
smoke-checked across all nine artifacts, both views and both map layers. Scientific
figures and the native video frames were visually inspected.

The Git-index check caught historical CSV newline normalization during final
packaging. The final branch stores the manifest-matching original bytes. Known
Python runtime caches are excluded from evidence inventory checks. Relevant
backend source digests remain pinned even where a package-wide start/end hash
changed during concurrent work on unrelated adapters and reports.

See [next experiments](next_experiments.md) for reliable catalog-wide co-design,
raw sensing/SLAM, richer geometry and coupled multi-drone transport.
