# Bench Catalog and Track Experiments Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline, with one final independent review.

**Goal:** Run exhaustive/evolutionary hardware comparisons with manufacturer static
data and multiple mission geometries, and define the payload-delivery extension.
**Architecture:** Preserve the outer optimizer interface and synthetic fixtures.
Pin bench data by hash; inject shared track profiles into simulation and replay.
**Tech Stack:** Python, existing pytest, MuJoCo 4.0.0, NumPy, Matplotlib.
**Spec:** `docs/superpowers/specs/2026-11-27-bench-tracks-design.md`

## Global Constraints

- No commits or pushes; preserve existing local work.
- Static manufacturer data is not flight calibration; label all assumptions.
- Separate search call budgets, oracle billing and replay rollouts.
- Preserve old synthetic behavior and version-2 artifacts.

## Review Focus

- Unknown or modified bench profiles must not fall back to synthetic energy.
- Geometry and path length must match references, MJCF and replay.
- Impossible openings must reject before physics and remain known infeasibility.
- Comparisons must not warm algorithm caches from the oracle.
- No-winner and truncated runs must remain usable report rows.

### Task 1: Sourced catalog and energy profile

Files: new `task2drone/bench.py`, `tests/test_bench.py`; modify catalog and adapter.
Interfaces: `bench_catalog()`, `bench_manifest()`, `bench_power_w(vehicle, thrusts)`.
- [x] Write/run failing source-value, voltage-scaling, identity, interpolation,
  supply-rejection and unknown-version tests.
- [x] Implement immutable source records and explicit assembly assumptions.
- [x] Run targeted tests and old fixture tests.

### Task 2: Shared track profiles

Files: new `task2drone/tracks.py`, `tests/test_tracks.py`; modify QuadSim and adapter.
Interfaces: `track_profile(environment_id)` returns shared path/track; mission
factory accepts profile and payload. Original behavior remains the default.
- [x] Write/run failing geometry, opening-rejection, payload and replay tests.
- [x] Inject path/track consistently; bump backend and preserve v2 replay support.
- [x] Run targeted tests plus a real flight on each new profile.

### Task 3: Reproducible study and application roadmap

Files: new `task2drone/flight_study.py`, `tests/test_flight_study.py`, docs and README.
- [x] Write/run failing independent-cache, cap, no-winner, comparison tests using
  a cheap injected evaluator.
- [x] Implement matrix CLI, full separately billed oracle, JSON/CSV, plots and
  best-flight artifacts; default methods exhaustive/evolutionary. Random remains
  available in the generic benchmark and single-race CLI.
- [x] Run 3 cost budgets across open/technical/restricted profiles and two
  evolutionary optimizer seeds; add centered-payload ablation.
- [x] Inspect results, plots and reproduced winner; update master goal and plan.
- [x] Run full suite and independent review, fix material findings, report evidence.

Ledger: use this file's execution notes below; no git-backed script commits.

## Execution notes

Ruling: retain current feature branch/workspace and leave everything uncommitted,
as the user explicitly requests local work and there is extensive existing work.
Ruling: inline execution; user delegated implementation choices. No extra approval
round for the already-authorized catalog/experiment work.
Pre-flight: Task 1 model identity is consumed by Task 2 adapter and Task 3 study;
Task 2 mission/profile factory is consumed by Task 3 and replay. No conflicts.

Task 1: complete. RED missing module; GREEN source/scaling/power/supply tests,
plus old contract fixtures (48 passed).
Task 2: complete. RED missing track registry; investigated failed 8-second narrow
flight (gate 2 outside conservative aperture), confirmed success at 10/12/14/16
seconds; use 12 seconds for the successful replay fixture. GREEN profile/replay
and old race CLI tests (8 passed). Original mass cap preserved at 1.5 kg.
Task 3: implementation complete, live experiments running. Initial full suite
122 passed. Fresh reviewer found identity fallback, unproven oracle gaps,
lossy condition paths and omitted capped-exhaustive plot curve. Added RED
regressions, fixed each; targeted suite 9 passed. Plot correction will be visually
checked after live runs. No changes to valid-flight dynamics were made by fixes.
Ruling: compare only the two requested optimizers in this physics matrix; random
remains in the generic benchmark. Avoid repeated deterministic exhaustive seeds.

Task 3: complete. Final suite: 125 passed (27.87 s). Live matrix: 12 conditions,
36 searches, 12 proven complete references, 396 requests, 1,845 physics rollouts
plus 12 winner reproductions. All caps respected; all search caches empty.
Additional 39-rollout finer pace sensitivity reduced the open battery-finalist
budget advantage from about 31% to about 4%; documented instead of overclaiming.
Reviewed corrected plot with capped exhaustive curve and explicit axis scales;
rendered/inspected payload video, metadata and bottleneck frame. V2 replay check
passed. Branch kept local/uncommitted under user's standing instruction.
