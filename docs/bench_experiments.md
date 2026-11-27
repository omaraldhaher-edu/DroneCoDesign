# Bench-catalog MuJoCo experiments — 2026-11-27

The new catalog and study runner execute the master goal's task/budget-dependent
hardware experiment. These are **bench-informed simulation results**, with
estimated assembly/frame/inertia/dynamic properties and unvalidated electrical
scaling. They do not establish real flight performance or finish calibration.
See [hardware_catalog.md](hardware_catalog.md) for all sources and assumptions.

## Experiment and billing

- Catalog: 27 combinations (three exact motor/prop pairs, three packs, three
  estimated frames). All four rotors use the same pair; fixed avionics count.
- Budgets: $210/$240/$300. Courses: open, technical, technical with one 0.43 m
  square opening; add a 300 g centered payload on that restricted course.
- Inner behavior: common reference paces **4, 6, 8, 10, 12 seconds**, fixed gains,
  measured ordered lap, physical gate/prop contacts enabled. Maximum mass 1.5 kg,
  minimum T/W 2, 10% battery reserve and 25 s measured-lap limit.
- Each condition: capped exhaustive ordering once, evolutionary seeds 0 and 7,
  **8 uncached hardware requests per search**, independent empty caches. Each
  request tries the same five reference paces. Static build/screen failures are
  free; adapter-only opening rejections consume a request but no physics rollout.
- Separately run a full 27-combination enumeration and fixed hardware with the
  same pace optimization. Seed 0 identifies deterministic physics, not robustness.

Completed **36 searches, 12 complete reference enumerations and 12 winner
reproductions**. All references proved their optimum within this catalog, model,
environment and finite pace grid. Search caps were respected; every search had
zero cache hits. Backend billing: **240 search + 144 oracle + 12 baseline = 396
requests**. Actual inner physics: **1,845 rollouts + 12 replay-validation rollouts**.
The additional finalist sensitivity below used 39 rollouts, separately billed.
Video rendering is also separate from optimization accounting.

## Selected designs

Complete-enumeration lap times (seconds); these use the coarse pace grid:

| Course / centered payload | $210 cap | $240 cap | $300 cap |
|---|---:|---:|---:|
| Open / 0 g | 6.085924 | 4.225109 | 4.186006 |
| Technical / 0 g | 6.063948 | 6.060162 | 6.060162 |
| Restricted / 0 g | 10.022317 | 10.020491 | 10.020491 |
| Restricted / 300 g | 10.019281 | 10.018505 | 10.018505 |

Representative winning BOM choices; frame length is center-to-rotor:

| Condition | Motor / prop | Pack | Frame arm | Actual cost | Total mass | Estimated lap Wh |
|---|---|---|---:|---:|---:|---:|
| Open, $210 | 2207 1900KV / DAL 5046 | 1300 mAh | 105 mm | $208.95 | 0.6294 kg | 0.758760 |
| Open, $240 | 2207 1900KV / DAL 5046 | 2200 mAh | 105 mm | $218.95 | 0.7724 kg | 2.137404 |
| Open, $300 | 2207 1700KV / HQ 5.5×4×3 | 1050 mAh | 150 mm | $241.95 | 0.7056 kg | 1.635302 |
| Technical, $210 | 2207 1700KV / HQ 5.5×4×3 | 1300 mAh | 105 mm | $208.95 | 0.6286 kg | 0.322978 |
| Technical/restricted unloaded, $300 | 2207 1900KV / DAL 5046 | 2200 mAh | 105 mm | $218.95 | 0.7724 kg | 0.450196 / 0.499771 |
| Restricted 300 g, $210 | 2207 1900KV / DAL 5046 | 1300 mAh | 105 mm | $208.95 | 0.9294 kg | 0.613983 |
| Restricted 300 g, $240/$300 | 2207 1700KV / HQ 5.5×4×3 | 2200 mAh | 105 mm | $218.95 | 1.0716 kg | 0.675452 |

The 7-inch propulsion pair did not win these minimum-time missions. Its extra
mass/size and battery requirements are not repaid by short-lap endurance. Larger
modeled frames are rejected by the restricted opening; the open $300 winner uses
a larger frame with the **5.5-inch** pair. Catalog frame size does not imply prop
size. Complete physical fields and cost breakdowns are in oracle trial vehicles
and the saved flight request.

## Interpretation and pace-grid sensitivity

Maximum T/W is not the objective. The maximum-T/W generic-static-feasible design
has the 1900KV pair, 1050 pack and 105 mm frame: T/W about 10.34 unloaded. On the
open coarse-grid study it runs 6.087571 s, while the $300 winner has T/W about
8.71 and runs 4.186006 s. The controller, inertia, collision/clearance and pace
grid affect which trajectories succeed. This is evidence against using T/W as
the sole ranking **inside this simulator**, not a validated real-world advantage
from adding mass.

The coarse grid exaggerates the budget jump. Re-evaluate the open-course
1900KV/105 mm finalists using reference paces **3.5–6.5 s in 0.25 s increments**:

| Pack | Winning reference pace | Measured lap | Estimated lap Wh |
|---|---:|---:|---:|
| 1050 mAh | 4.25 s | 4.401825 s | 1.337214 |
| 1300 mAh | 4.25 s | 4.399348 s | 1.408860 |
| 2200 mAh | 4.00 s | 4.225109 s | 2.137404 |

The $210 versus $240 finalist difference shrinks from roughly 31% to **4%**.
This sensitivity checks three battery finalists, not every hardware design, so
it does not establish new full-catalog optima. Controller tuning could change
the ranking further. The larger pack's extra capacity is barely used here; it
wins through modeled behavior, not an active endurance requirement.

On technical/restricted tracks, budget-dependent winner changes alter lap time
by only a few milliseconds. Do not describe these as meaningful calibrated
hardware improvements. The slightly faster loaded than unloaded lap likewise
does not show that payload improves physical performance.

## Search comparison

At the equal 8-request cap:

| Method | Runs | Exact reference objective reached | Within 1 ms |
|---|---:|---:|---:|
| Exhaustive ordering | 12 | 7 | 11 |
| Evolutionary, seeds 0/7 | 24 | 20 | 22 |

At open/$240, capped enumeration misses the best design by 1.853041 s while
both evolutionary seeds find it. At open/$300, capped enumeration finds the
best and evolutionary seeds miss it by 0.039103/0.006547 s. These small-space,
two-seed results do not establish general algorithm superiority. At $210 only
four candidates need expensive evaluation, so both methods can finish enumeration
under the cap. A capped exhaustive run is distinguished from the separately
billed full reference in the plot and CSV. Unknown oracle outcomes would retain
an incumbent but suppress optimality-gap claims; none occurred in these references.

## Artifacts and reproduction

Generated, gitignored local artifacts:

- `runs/bench_summary_v1/study.json`, `comparison.csv`, `comparison.png/.svg`:
  combined conditions, raw summary/proof fields and algorithm comparisons.
- `runs/bench_open_v1`, `runs/bench_technical_v1`, `runs/bench_restricted_v1`:
  full request/result/trial logs, full oracles, convergence, Pareto samples,
  source manifests and reproduced `best_flight.json` per budget.
- `runs/bench_pace_sensitivity_v1/sensitivity.json`: all 39 finer-grid rollouts.
- `runs/bench_restricted_v1/payload_winner.mp4`: 16.35 s, 20 fps, three views;
  PNG snapshot and `payload_narrow_gate.png` show the modeled payload flight.
  Payload currently affects centered mass/inertia and has no separate visual box.

From the repository root, activate `.venv`. These are the executed study
commands; choose new output directories to rerun:

```sh
python -m task2drone.flight_study --tracks open_figure8_v1 \
  --budgets-usd 210 240 300 --optimizer-seeds 0 7 --max-evaluations 8 \
  --plots --output runs/bench_open_v1
python -m task2drone.flight_study --tracks technical_figure8_v1 \
  --budgets-usd 210 240 300 --optimizer-seeds 0 7 --max-evaluations 8 \
  --plots --output runs/bench_technical_v1
python -m task2drone.flight_study --tracks restricted_figure8_v1 --payloads-kg 0 0.3 \
  --budgets-usd 210 240 300 --optimizer-seeds 0 7 --max-evaluations 8 \
  --plots --output runs/bench_restricted_v1
```

Watch the existing 300 g winner on macOS (explicit Python bypasses the launcher
shebang problem caused by spaces in this checkout path):

```sh
python .venv/bin/mjpython -m task2drone.replay \
  runs/bench_restricted_v1/restricted_figure8_v1_payload_0.3/budget_300/best_flight.json \
  --seconds 30
```

Validation: `python -m pytest -q` → **125 passed**. Old v2 synthetic replay
reconstruction also passed; all 12 new winner artifacts were validated. Plots,
video metadata and frames (including the bottleneck crossing) were inspected.
Independent review findings were fixed with failing-then-passing regressions.
No commits, merge or push were performed.

The next application is [payload delivery through a narrow passage](payload_delivery.md):
independent payload/gap sweeps first, then actual pickup/delivery/return phases,
a short-narrow versus long-wide route choice, and disturbed held-out validation.
