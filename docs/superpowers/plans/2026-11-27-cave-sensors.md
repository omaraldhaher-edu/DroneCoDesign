# Cave Sensor Co-design Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline; independent catalog work uses dispatching-parallel-agents. One fresh whole-change review before final push.

**Goal:** Demonstrate sensor/compute/hardware-dependent cave missions and auditable optimization.
**Architecture:** New cave modules behind the existing outer evaluator; raycast observations feed a measured map and online planner. Fast dynamics for search; native rigid-body verification separately.
**Tech Stack:** Python, NumPy, MuJoCo 4.0.0, Matplotlib, pytest.
**Spec:** docs/superpowers/specs/2026-11-27-cave-sensors-design.md

## Global Constraints

- Simulation-only, sourced representative part specs with explicit engineering assumptions.
- Preserve racing contracts; composite assemblies decode all five hardware choices.
- No truth map in planner; thermal alone supplies no metric depth.
- Complete raw failures, exact search/behavior debit and reproducible provenance.
- Autonomous implementation choices are delegated by the user; no design approval pause.

## Review Focus

- Occluded targets and obstacles cannot leak into the measured map.
- Empty/noisy range returns must not clear space behind a hit.
- Same seeds/settings reproduce outcomes; cache identity includes environment/sensors.
- Compute and sensors add physical/electrical/cost penalties once, not twice.
- Point-mass success and native collision-free completion remain different claims.

### Task 1: Sensor catalog (isolated delegate)
- [x] Verify official 2D/3D lidar, depth and thermal specifications; hash serializable catalog.
- [x] Validate additive bundles/compute and source/model separation with focused tests.

### Task 2: Environment, sensing and map
Files: task2drone/cave_world.py, task2drone/cave_perception.py, tests/test_cave.py.
- [x] RED occlusion, metric/no-return mapping, deterministic procedural layouts and valid starts.
- [x] Implement 3D voxel cave, ray acquisition, occupancy update, sensor latency and target observations.
- [x] GREEN tests, including active depth in darkness and 2D vertical blind spots.

### Task 3: Online planner and hardware evaluator
Files: task2drone/cave.py, task2drone/cave_study.py; extend tests/test_cave.py.
- [x] RED unknown-map route planning, dynamics limits, composite hardware accounting and budgets.
- [x] Implement A*/frontiers, receding motion, dead-reckoning surrogate and equal behavior portfolio.
- [x] Run full simulated oracles and offline exhaustive/evolutionary/random comparisons, light/budget studies and held-out finalists.

### Task 4: Native verification and evidence
Files: task2drone/cave_replay.py, docs/cave_experiments.md, results/cave_v1.
- [x] Verify saved paths using actual MuJoCo control/collision/energy; do not bypass failed paths.
- [x] Plot maps/path/BOM/feasibility/convergence and create a presentation demo.
- [ ] Independent review, full regression/integrity checks, update master goals and push.

## Execution ledger

Core tuning checkpoint A pushed as 0783a4a. Delivery and frozen-plan validation
continue in isolated modules while cave work proceeds. Existing working branch
is retained as authorized; no second checkout or destructive history changes.

The first four 96-design cave oracles completed, and nine selected routes passed
native retimed state-feedback verification. Independent review then found
panorama rotation charged inconsistently and an unsupported symmetric MID-360
mounting assumption. Preliminary data and its source snapshot were preserved
under runs/cave_preliminary_v1; they are not final comparison evidence. Corrected
v2 uses one shared yaw rotation, per-heading recognition frames, actual native
MID-360 [-7,+52] elevation, and exact integer-width voxel passages. Three new
regressions failed before fixes. Stress checks gain a same-noise control. A
separate positive-flight racing contact audit preserves historical backends.

V2 semantic audit passed: 384 candidate trials, 1,152 four-behavior rollouts,
9 exact winner reproductions/native routes and 108 offline searches. Its first
150-rollout frozen validation found 0/8 warm-search completions for selected
thermal winners, despite nominal successes. Preserve V2 and its source snapshot
in results/cave_v2 and the failed tests in results/cave_validation_v2. Those
seed pairs (layout 1–8 / observations 101–108) are now development data.

V3 adds reachable frontier/search coverage, recovery/return planning, modality-
separated randomness and task-scoped recognition. Every hardware gets four
behaviors × three training noise seeds (0,17,29), and one common behavior must
complete all three for training feasibility. New held-out layout seeds 101–108
and observation seeds 1001–1008 stay untouched until the implementation freezes.
The parent owns study/validation/audit/report glue; cave_navigation_upgrade owns
cave.py, cave_navigation.py and focused tests. Keep the finite training model
and the independent native route checks distinct.

V3 completed: 384 candidate trials, 3,456 training rollouts, nine seed-zero
reproductions and nine native verifications, each solved once with two videos.
New-layout validation has 148 complete records (96 held-out, 48 stress/control,
four ablations). Both passage winners complete 8/8; search and vertical winners
remain partly fragile, and all negative results are retained. Independent v3
review found no generation blockers; three audit P2s were fixed with RED/GREEN
tests (exact shared behavior linkage, native negative/unknown outcomes, complete
held-out role/split/summary reconciliation before seal). Audit reports 12 frozen
plans and all 148 validation flights. Joint racing CLI now supports both outer
methods and equally tuned baseline; three real integration tests passed.

Final verification: 224 tests passed in 88.99 s; targeted audit tests also pass.
The sealed inventory covers 247 evidence files (32,897,894 bytes). A final Git
transport check found an initially normalized CSV from checkpoint A; reapplying
the result attributes with git add --renormalize restored exact archived bytes.
The new --git-index check confirms all 248 result/index blobs, including the
suite manifest, match the working evidence byte-for-byte. Commit/push follows
this execution record; no full-project completion claim is made.
