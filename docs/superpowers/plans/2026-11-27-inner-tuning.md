# Inner Tuning and Presentation Evidence Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline. Use a fresh independent review before each push checkpoint.

**Goal:** Jointly tune hardware-specific behavior, rerun maps, push, then develop simulation-only evidence for a 10-minute project presentation.
**Architecture:** Separate tuned backend and complete replayable flight plans;
existing outer core stays black-box. Follow with independent validation and a
delivery adapter, preserving legacy artifacts.
**Tech Stack:** Existing Python, MuJoCo 4.0.0, NumPy, pytest, Matplotlib; no new heavy optimization framework.
**Spec:** docs/superpowers/specs/2026-11-27-inner-tuning-design.md

## Global Constraints

- User now authorizes commits/pushes on the current feature branch.
- Simulation-only project, no measured hardware data; no calibration claims.
- Equal behavior optimization protocol for hardware candidates and fixed baseline.
- Native numerical/timeout failures never become proven task infeasibility.
- Preserve v2/v3 replay and keep new solver/scenario inputs in versioned identity.

## Review Focus

- Path shaping must preserve every gate pose/tangent and finite derivatives.
- Adaptive search must respect bounds, exact caps and deterministic identity.
- Successful selected plans must reproduce without tuning or missing parameters.
- Fair comparisons must account for different rollout/training costs and incomplete outcomes.
- Validation must freeze tuned plans and separate physical changes from controller knowledge.

### Task 1: Parameterized controller and trajectory

Files: new sim/codesign_sim/trajectory.py, sim/codesign_sim/tracking_controller.py,
task2drone/inner.py, tests/test_inner.py; small legacy-controller bookkeeping only.
- [x] RED gate preservation/derivative, plan validation and bounded-feedforward tests.
- [x] Implement typed plans, smooth gate timing/path family and feedforward controller.
- [x] GREEN targeted tests plus legacy-flight regression.

### Task 2: Joint inner solver, adapter and replay

Files: new task2drone/adapters/tuned.py; modify adapter hooks, replay and sweep.
- [x] RED budget/determinism/feasibility/provenance and selected-plan replay tests.
- [x] Implement bounded derivative-free tuning, complete diagnostics and cap accounting.
- [x] GREEN real tuned flights, old suite, before/after pilot and larger-cap sensitivity.

### Task 3: Sweeps, review and push checkpoint A

- [x] Full 25-cell sweep with equally tuned fixed-hardware baseline; existing outer comparisons preserved.
- [x] Reproduce winners, inspect plots, archive compact reproducible evidence in tracked results.
- [x] Fresh review, regressions/fixes, full tests and remote-history check.
- [x] Commit/push current branch, including master_goal.md and earlier authorized source work (0783a4a).

### Task 4: Verification and independent scenario evaluation

- [x] Implement/test versioned physical-parameter/disturbance scenarios with nominal controller knowledge.
- [x] Nominal/finer-timestep/parameter checks and common held-out frozen-plan runs.
- [x] Archive metrics, failures and robustness/sensitivity figures with explicit simulation assumptions.

### Task 5: Complete delivery simulation

- [x] Specify/test pickup, dwell, carry, delivery, return, reserve and payload transitions.
- [x] Implement centered rigid-payload geometry, correct mass/inertia phases and scorer.
- [x] Run equally capable baseline/co-design cases and frozen one-factor checks; inspect replay.

### Task 6: Presentation evidence and push checkpoint B

- [x] Audit supported claims, uncertainty, reproducibility, plots, BOMs and failure examples.
- [x] Create 10-minute outline/report/demo assets; update master goals and next experiments.
- [ ] Independent review, required tests, commit/push final simulation evidence checkpoint.

### Subsequent user request: cave/sensor suite

After the core checkpoints, extend depth/breadth with a cave environment, unknown
space navigation, low-light conditions and a sourced sensor/compute catalog
including 2D/3D lidar, depth and thermal. Implement actual sensor-dependent
observations, processing/mapping and planning, plus complete hardware/sensor/task
co-design. Simulation-only; label idealized sensor models and validate controlled
ablations. Add a separate design/implementation plan after the existing priorities.
User requested an autonomous overnight effort and an impressive working suite;
do not replace the active tuning/delivery/validation objective with this extension.

## Execution ledger

Ruling: preserve current Outer-Loop-Optimization workspace; it contains extensive
authorized local work. User's new push instruction supersedes prior no-push rule.
Ruling: “34 points” interpreted as the four priorities from the prior answer;
user clarified simulation-only and an iterative presentation in a week. Replace
unavailable physical calibration with simulator verification and bounded sensitivity.
Pre-flight: Task 1 plans feed Task 2 search/replay; Task 2 immutable selected plans
feed frozen validation and delivery. Preserve schemas and legacy backend dispatch.

Task 1 complete: 5 initial tests GREEN after missing-module RED. Analytic path/
timing derivatives verified by finite differences; all gate centers/tangents
preserved. Tracking feedforward frame/rate bound test passed.
Task 2 implemented: exact 32-rollout cap, legacy anchors, joint local gain/path/
timing search, replayable selected plan and same-evaluation baseline. Real pilot
at 300 g: .35 m gap 9.9712 s, .43 m 5.6457 s, .7 m 4.2916 s. JSON flat settings
normalize numbers to float, so restore integral budgets/seeds explicitly and
reject fractions. Fixed legacy two-argument simulation hook regression. Added
RED/GREEN selected-plan trace-membership check and explicit executed-rollout
debits. Targeted 20 tests passed; later seed-precision regression also fixed.
Fresh reviewer review_joint_tuning is auditing checkpoint A. Bound optimizer
seed to [0,2**53) so flat numeric request hashing cannot merge distinct RNG seeds.
Full sweep running in runs/payload_gap_joint_v1, log
/private/tmp/dronecodesign-payload-gap-joint.log (exec session 97427). Three workers,
32 rollouts per hardware, all 25 cells. Remote fetched; HEAD 1f191ef includes Alan's
sim setup and is ahead of origin/Outer-Loop-Optimization (714473e), with no new
teammate commits. Nothing committed/pushed yet.

Checkpoint-A archive review found concrete audit gaps. Added 11 RED regressions
for duplicate/mislabeled cells/designs, invalid rollout/baseline summaries,
incomplete inventories/sizes/formats, transactional cleanup and mismatched
comparisons. Reworked exporter to rebuild summaries/CSV from audited raw trials,
derive rollout debits, validate request identity/grid coverage, stage/verify/rename
archives, and distinguish execution-time from export-time provenance. Future
sweeps capture start/end code/software fingerprints; current already-running
sweep honestly has no generating fingerprint. Default seed-zero physics/search
outputs are unaffected by these audit/exception/validation corrections.
Audit suite reached 14 GREEN, then added one provenance distinction test. Last
full pre-audit-expansion suite: 148 passed. Full expanded suite is running.

Checkpoint A verified: expanded full suite 160 passed in 48.42 s. Exported 675
trials/335 backend requests/6,048 tuning rollouts into results/joint_tuning_v1;
all 16 winners reproduced, archive inventory/hash audit passes. Four 96-cap
refinements (384 additional rollouts) have identical first-32 prefixes and
reproduced winners, matching start/end generating code hashes. Heavy/narrow
case still improves 18.1%, explicitly reported as nonconverged. Report and
README/master links added; commit/push next.

Checkpoint A committed and pushed as 0783a4a on Outer-Loop-Optimization.
Task 4: 180 frozen flights reproduce all six nominal plans and expose substantial
disturbance fragility. Separate retiming uses 128 training and 168 fresh test
flights; completion improves from 3–7 to 12–20/20, with slower laps. Both archive
verifiers pass. Task 5: two complete delivery cells cover 54 catalog rows, 96
delivery rollouts, four exact replays and six frozen one-factor tests. Distinct
pickup/drop/return states and collision/mass/inertia transitions are verified.
No hardware calibration or global robust optimum is claimed. Cave work proceeds
under the separate 2026-11-27-cave-sensors plan before final evidence push.
