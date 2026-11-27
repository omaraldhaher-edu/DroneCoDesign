# Payload and square-opening sweep — 2026-11-27

Based on `master_goal.md`: demonstrate task-dependent build choices while
preserving feasibility, raw metrics, failures, provenance and reproducibility.
The experiment remains a **centered-payload gate-lap precursor**; it has no
pickup/dropoff, payload box/attachment, COM offset or onboard perception.

## Configuration and evidence

- Fully enumerated the 27-combination EMAX/Tattu/estimated-frame catalog in each
  of **25 cells**: payload 0/0.3/0.6/0.8/1.0 kg × opening
  0.30/0.35/0.43/0.50/0.70 m.
- Cost cap **$300**, takeoff-mass cap **1.5 kg**, minimum T/W 2, 10% energy
  reserve and 25 s lap deadline. Same technical figure-eight path in every cell.
- Gate 2's width **and height** vary together because the current gate model is
  square; the other five openings stay 1.5 m. Canonical
  `technical_gap_v1:<width>` IDs reconstruct this geometry without mutable
  registration. Conservative envelope plus 5 mm clearance per side is required.
- Fixed-gain controller, reference paces **6/8/10/12/14/16 s**, deterministic
  evaluator seed 0. Best measured successful lap is selected. Proof applies only
  to the finite catalog, tested behavior grid, model and mission limits.
- Fresh independent evaluator/cache for each cell; three local CPU worker
  processes. Completed cells are saved incrementally; worker failures preserve
  later successful results and identify failed cells/incomplete billing.

All **675 candidate trials** were recorded. All 25 enumerations completed with
known outcomes: **16 feasible cells, 9 no-success cells, zero unknown cells**.
The sweep used **335 backend requests and 1,134 actual physics rollouts**. Adapter
geometry rejections consume requests without running physics; build and generic
static rejections are free. All **16 selected winning flights reproduced** with
the current code, billed as 16 additional rollouts.

## Feasible-design counts

Each count is out of all 27 catalog combinations, including combinations that
cannot be built. Zero is scoped to the model and limits above.

| Payload (kg) | 0.30 m | 0.35 m | 0.43 m | 0.50 m | 0.70 m |
|---|---:|---:|---:|---:|---:|
| 0.0 | 0 | 3 | 12 | 20 | 20 |
| 0.3 | 0 | 3 | 12 | 20 | 20 |
| 0.6 | 0 | 3 | 12 | 19 | 19 |
| 0.8 | 0 | 2 | 8 | 8 | 8 |
| 1.0 | 0 | 0 | 0 | 0 | 0 |

Best measured lap times (seconds), on the common finite pace grid:

| Payload (kg) | 0.30 m | 0.35 m | 0.43 m | 0.50 m | 0.70 m |
|---|---:|---:|---:|---:|---:|
| 0.0 | ∅ | 12.016 | 10.020 | 8.032 | 8.032 |
| 0.3 | ∅ | 12.015 | 10.019 | 8.029 | 8.029 |
| 0.6 | ∅ | 14.014 | 10.017 | 8.028 | 8.028 |
| 0.8 | ∅ | 14.014 | 10.017 | 8.028 | 8.028 |
| 1.0 | ∅ | ∅ | ∅ | ∅ | ∅ |

## Component changes and limits

- **Motor/prop:** the 0.35 m passage permits only the 2207 1900KV/DALPROP 5046
  pair on the compact frame. The 1700KV/HQ 5.5-inch pair's modeled envelope plus
  margin is 0.3597 m, too wide. For wider openings, the exact winner switches
  from 1900KV unloaded to 1700KV with payload in this grid.
- **Battery:** the exact unloaded winner uses the 2200 mAh pack. At 0.3 kg payload
  and 0.35 m width the 1300 pack wins; at 0.6 kg, the 2200 pack wins. At 0.8 kg
  payload, all 2200-pack builds exceed the takeoff-mass cap; the 1300 pack wins.
- **Frame:** the **105 mm arm frame wins every feasible cell**. The 120/150 mm
  frames do not become exact winners in this task/grid. Larger openings increase
  which frames/props can be used, even when the fastest selected frame is constant.
  The 7-inch propulsion pair does not win these short minimum-time missions.
- **Empty column:** no catalog envelope fits the 0.30 m opening with the required
  margin. The smallest is 0.347 m including margin.
- **Empty row:** a 1.0 kg payload exceeds the 1.5 kg takeoff cap for every build.
  Even the lightest empty design is 0.6056 kg. This is a mission-limit rejection,
  not evidence that these motors universally cannot lift 1 kg. `--max-mass-kg`
  is configurable for a separate experiment.

Every feasible cell contains multiple designs within **20 ms** of its exact
winner. `near_optimal_count` includes the winner; a count of three means two
alternatives. Plot stars indicate this practical tolerance, **not statistical
confidence**. In the widest sampled opening, all successful designs fall within
that tolerance. Do not interpret small color changes or slightly faster loaded
laps as validated physical improvements. Narrowing the passage changes the
successful pace substantially; battery/motor ties still require controller and
model refinement, as found in the earlier pace-sensitivity study.

All nine empty cells are static-limit rejections in this grid. The report/plot
also support tested-flight failure, unknown outcomes and unproven feasible
incumbents; tests exercise those cases. A timeout never becomes a proven empty
region. The envelope is conservative and payload volume is absent, so these are
not complete real-world passage-feasibility claims.

## Representative evolutionary checks

Ran independent evolutionary searches on three representative cells (seeds 0/7,
8 uncached request cap, population 4). The map's full enumerations are separately
billed reference results, not equal-budget algorithm competitors.

| Cell | Seed 0 gap to full reference | Seed 7 gap |
|---|---:|---:|
| 0 kg / 0.35 m | 0 | 1.222 ms |
| 0.6 kg / 0.70 m | 0 | 0.0013 ms |
| 0.8 kg / 0.70 m | 0 | 0 |

All six searches respected their cap and had zero cache hits. Additional billing:
**48 requests, 216 physics rollouts**. These checks show that the evolutionary
optimizer handles the parameterized environment; they do not establish general
algorithm superiority or meaningful differences between near-tied hardware.

## Artifacts and commands

Generated, gitignored outputs:

- `runs/payload_gap_v1/payload_gap.png/.svg`: motor/prop, battery, frame, lap-time,
  feasible-count and outcome maps; selected cells, empty regions and near-ties.
- `runs/payload_gap_v1/sweep.json`, `cells.csv`, `catalog_sources.json`:
  configuration, source snapshot, per-cell status, failures and selection.
- Per-cell folders: full `run.json`, `trials.jsonl`, `cell.json`; successful cells
  also contain reproduced `best_flight.json` (paths are listed in `sweep.json`).
- `runs/payload_gap_evolutionary_v1/comparison.json` and per-seed logs:
  six independent representative evolutionary checks.

Run from the repository root with `.venv` active; use a new output directory:

```sh
python -m task2drone.payload_gap --workers 3 --plots --output runs/my_payload_gap_map

# Customize a new experiment; width and height vary together.
python -m task2drone.payload_gap --payloads-kg 0 0.4 0.8 \
  --gaps-m 0.35 0.43 0.6 --max-mass-kg 1.5 --cost-budget-usd 300 \
  --min-lap-time-s 8 --max-lap-time-s 16 --lap-time-step-s 1 \
  --workers 3 --plots --output runs/my_refined_gap_map

# Inspect/replay a near-mass-boundary winner on macOS.
python .venv/bin/mjpython -m task2drone.replay \
  runs/payload_gap_v1/payload_0.8_gap_0.7/best_flight.json --seconds 30
```

Representative evolutionary runs use the generic CLI with the exported catalog,
mission and common settings. For example, after this experiment:

```sh
python -m task2drone.optimize \
  --catalog-json runs/payload_gap_evolutionary_v1/catalog.json \
  --mission runs/payload_gap_evolutionary_v1/mass_boundary/mission.json \
  --settings-json runs/payload_gap_evolutionary_v1/settings.json \
  --evaluator task2drone.adapters.mujoco:MujocoTaskEvaluator \
  --backend alan-mujoco-4.0.0-v3 --fidelity rigid-body-estimated-energy-v1 \
  --method evolutionary --population-size 4 --max-evaluations 8 --optimizer-seed 7 \
  --output runs/my_boundary_evolutionary
```

Validation: **134 tests passed**. Added identity/invalid-input tests, physical
aperture checks at nearby widths, fresh-process replay, empty/unknown/unproven
classification and serial/parallel failure preservation. Independently reviewed
and fixed gate-position rounding and worker-result loss using observed failing
then passing regressions. The all-empty plotting case and lossless axis labels
were also checked. Plots were visually inspected; all 16 winners reproduced.
No commits, merge or push were performed.

Next, follow [research_roadmap.md](research_roadmap.md): calibration and a stronger
inner solver; delivery phases and held-out tests; stable task/environment/
observation contracts and a thin configuration tool; then onboard sensing,
lighting-aware hardware/compute search and cooperative transport experiments.
