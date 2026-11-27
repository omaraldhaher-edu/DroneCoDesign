# Payload Gap Sweep Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline, then one fresh independent review.

**Goal:** Produce reproducible best-component and empty-region maps and a grounded roadmap.
**Architecture:** Canonical parameterized track family behind the current adapter;
one full exhaustive run per cell, process-level parallelism, complete trial logs.
**Tech Stack:** Existing Python, pytest, NumPy, MuJoCo 4.0.0 and Matplotlib.
**Spec:** docs/superpowers/specs/2026-11-27-payload-gap-design.md

## Global Constraints

- Base choices and completion criteria on master_goal.md; keep old tracks intact.
- No commits/pushes; preserve extensive existing local work.
- Distinguish model/grid infeasibility from unknown or truncated search.
- Keep sensor/multi-agent research as future plans, not claims of implementation.

## Review Focus

- Distinct widths must have distinct stable identity and geometry after reload.
- Complete request validation precedes any expensive work/output mutation.
- Failed/timeout evaluations must not make an empty cell a proven infeasibility.
- Categorical legends/colors and numeric maps must match the raw selections.
- Worker-process exceptions must leave partial results usable and visible.

### Task 1: Parameterized gate geometry

Files: task2drone/tracks.py, tests/test_payload_gap.py.
Interface: gap_environment_id(width_m) -> str; track_profile accepts that family.
- [x] RED: invalid/nonfinite/colliding identities and geometry/replay tests.
- [x] Implement canonical width encoding and physical-domain validation.
- [x] GREEN: targeted tests and old track/replay fixtures.

### Task 2: Exhaustive sweep runner and maps

Files: task2drone/payload_gap.py, tests/test_payload_gap.py.
Interface: run_sweep(output, payloads_kg, gaps_m, settings, workers, evaluator_factory).
- [x] RED: complete/empty/unknown cells, independent identities and prevalidation.
- [x] Implement per-cell full logs, failure accounting, near-optimal alternatives,
  partial progress, local process workers, JSON/CSV and labeled scientific maps.
- [x] GREEN: cheap injected evaluator tests and two-cell real CLI process smoke.
- [x] Run full live 25-cell sweep; inspect maps and reproduce selected winners.

### Task 3: Roadmap, experiments and review

Files: docs/payload_gap_experiments.md, docs/research_roadmap.md, master_goal.md, README.md.
- [x] Document measured outcome and limits, commands, artifact paths and billing.
- [x] Map core completion gates to task/environment UI, sensors/lighting and teams.
- [x] Independent review; fix material issues with RED/GREEN regressions.
- [x] Full tests, replay/artifact checks, plots QA and unchanged Git HEAD.

## Execution ledger

Ruling: preserve current feature checkout, user-delegated defaults and no-commit
instruction. No design approval pause for this specifically authorized extension.
Pre-flight: Task 1 canonical environments feed Task 2 cache/request identity;
Task 2 raw results feed Task 3 claims. No conflicting contracts found.

Task 1: complete. RED missing gap_environment_id/module; targeted GREEN 13 tests
including old tracks, actual flight and fresh-process replay.
Task 2: complete. 25 cells × 27 candidates = 675 recorded trials. 16 feasible,
9 statically empty, zero unknown. 335 backend calls / 1,134 inner rollouts.
All 16 winning flights reproduced with current precision-corrected geometry,
billed as 16 extra rollouts. All calls and rollout counts audited from raw logs.
Ruling: parameterized gates remain square because that is the existing physical
gate model; document both width and height varying together. No payload volume.
Ruling: primary maps use complete enumeration, with separately billed representative
evolutionary checks (6 runs, 48 calls / 216 rollouts). No equal-budget superiority
claim. Exact selected frame stays compact; do not force different choices.
Task 3: complete. Fresh independent review found gate rounding and dropped
successful futures after a worker error. Both reproduced in RED tests and fixed;
targeted 9 tests passed, full suite 134 passed (34.10 s). Corrected lossless axis
labels and archived-source legends; all-empty plot smoke passed. Near-optimal
counts include winner, an engineering tolerance rather than confidence interval.
Roadmap added to master_goal.md and docs/research_roadmap.md. HEAD remains
1f191ef; all changes local/uncommitted and no push.
