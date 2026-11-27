# MuJoCo Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Run exhaustive/evolutionary catalog optimization on measured simulated gate-racing performance and replay the best drone.

**Architecture:** A replaceable `MujocoTaskEvaluator` maps the existing resolved
vehicle into Alan's simulator. A race CLI creates the mission, runs the unchanged
search methods and writes the exact winning request; replay uses that request.

**Tech Stack:** Python 3.11+, MuJoCo CPU, NumPy, optional Matplotlib/imageio, pytest.

**Spec:** `docs/superpowers/specs/2026-11-26-mujoco-integration-design.md`

## Global Constraints

- Four identical propulsion units, one battery and one discrete frame; no new hardware search dimensions.
- Energy is an explicitly synthetic actuator-load power estimate.
- Keep changes local; do not push or commit.
- Use current feature checkout to preserve uncommitted work and the user's runnable environment.

## Review Focus

- Out-of-order/duplicate/missed gates must not count as a completed lap.
- Simulator mass/inertia must match the resolved request exactly.
- Runtime limits and unsupported mission/settings must be explicit.
- Replay must use the same physics, controller and reference pace as evaluation.
- A run with no successful flight must not invent a winner or replay artifact.

## Task 1: Model mapping and ordered race scoring

Files: `task2drone/adapters/mujoco.py`, `sim/codesign_sim/sim.py`, simulator package
metadata, and `tests/test_mujoco_adapter.py`.

Produces `vehicle_to_design(vehicle)`, `vehicle_mjcf(vehicle)`, `GateRaceTracker`
and optional `QuadSim(..., model_xml=None)`.

- [x] Write behavioral tests for exact aggregate physical properties, rotated
  aperture interpolation, ordered lap completion and invalid gate sequences.
- [x] Run tests and observe failure for the missing implementation.
- [x] Implement mapping/scoring and optional XML injection; run focused tests.

## Task 2: Evaluator and flight fixture

Files: adapter, `task2drone/catalog.py`, `examples/mujoco_*.json`, adapter tests.

Produces `MujocoTaskEvaluator.evaluate(EvaluationRequest) -> EvaluationResult`,
`flight_catalog()`, `race_mission()` and documented default race settings.

- [x] Write tests for actual successful/failed flights, estimated power/energy,
  strict settings, deterministic outcomes and coherent provenance.
- [x] Run and observe missing-behavior failures.
- [x] Implement fixed pace-grid rollout, safety/energy/deadline checks and
  structured diagnostics; run focused and complete test suites.

## Task 3: Search, replay and project evidence

Files: `task2drone/race.py`, `task2drone/replay.py`, shared output helper,
`tests/test_race_cli.py`, README, simulator contract and master roadmap.

Consumes existing `optimize(service, config)` and Task 2 evaluator/mission.
Produces `python -m task2drone.race`, per-run winner artifact and
`mjpython -m task2drone.replay PATH` (or headless video).

- [x] Write failing CLI/replay tests, including no-feasible-result behavior.
- [x] Implement run saving and exact winner reconstruction; verify CLI tests.
- [x] Run full exhaustive and evolutionary studies with common settings, plus
  fixed hardware; save real-flight metrics and preview a winner video.
- [x] Check proposal availability and reconcile project completion checklist, scope and
  limitations; run complete tests and final independent code review.

## Execution ledger

- Ruling: Execute inline without another approval round, per the user's earlier
  authorization to assume routine design choices. No worktree relocation or
  commits: the optimizer being integrated is still uncommitted in this checkout.
- Pre-flight: Task 3 consumes Task 2's evaluator and Task 1's mapping; replay must
  reuse the same construction function rather than duplicate model assumptions.
- Task 1 complete: exact MuJoCo aggregate mass/inertia, interpolated ordered
  gates and rotated/clearance checks pass. Found and fixed upstream radians vs
  degrees gate orientation bug with a RED-to-GREEN regression test.
- Task 2 complete: actual successful, repeated deterministic and failed flights,
  strict settings, timeout and power-unit checks pass. Environment uses a local
  .venv with MuJoCo 4.0.0; legacy cross-version NumPy path was removed from tests.
- Ruling: default reference grid 4..8 s in 0.5 s increments, based on observed
  collisions at 3/4 s and successful laps at 5+ s. This is a finite pace-grid
  optimization, not continuous trajectory optimization or an RL policy.

- Task 3 complete: exhaustive and evolutionary search each evaluated all eight
  flight configurations and selected the same measured 5.100211107 s winner.
  Added three-arm baselines, a $325 budget case, trajectory/video and replay.
- Ruling: the available dronecodesign.pdf is a background research paper, not
  the course proposal. Use master_goal.md for project acceptance criteria until
  the referenced original proposal becomes available; do not import mandatory
  fabrication/RL goals from the paper.
- Final review: a fresh independent reviewer found six Important issues. All
  were reproduced RED and fixed in one pass: Linux graphics selection ordering,
  optional test dependencies, finish-energy interpolation, propeller contacts,
  unknown numerical solver outcomes and full replay/runtime validation.
  Final full suite: .venv/bin/python -m pytest -q -> 110 passed in 17.61 s.
  With NumPy unavailable: 86 passed, 3 simulator modules skipped.
- Ruling: backend advanced to alan-mujoco-4.0.0-v2 to isolate corrected energy
  and collision behavior from older cache/replay entries. Verified runs:
  runs/mujoco_exhaustive_v2, runs/mujoco_evolutionary_v2 and
  runs/mujoco_budget325_v2. Pre-review v1 artifacts are retained, not reused.
- Final verification: offline wheel installation outside the checkout created
  and stepped MuJoCo; JSON replay validation, compileall and git diff checks
  passed. Re-rendered v2 MP4/PNG and inspected its three-camera image and
  comparison figure. Winner: 0.72 kg, $350 synthetic cost, 5.100211107 s,
  0.381637446 Wh estimated lap energy. Hardware-only advantage over equally
  pace-optimized fixed hardware is about 0.15%, not a large general advantage.
- Final: minor (deferred): constant frame-step rounding at 30 FPS produces about
  2% playback-speed error. Physics lap timing is unaffected; the delivered video
  uses 20 FPS, exactly divisible into the 2 ms timestep.
- Ruling: launch mjpython through the venv Python interpreter because its pip
  script shebang cannot handle spaces in this checkout path; simulator source
  and the installed environment are otherwise unchanged by the workaround.
- Finish: current feature branch and all uncommitted work preserved. No commits,
  branch merges or pushes were performed during integration.
