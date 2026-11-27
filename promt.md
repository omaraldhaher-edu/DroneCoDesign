# Codex Prompt — Step 1: Freeze the Outer/Inner API and Prove the Integration Seam

You are working on **Task2Drone**, a task-driven multirotor co-design research/course project. First read [`master_goal.md`](./master_goal.md) in full; it is the project roadmap and its scope decisions are authoritative for this task. Then inspect the **actual repository structure, existing Python code, tests, dependency files, and README** before choosing paths or changing anything. Do not assume the repository is empty or rewrite functional work.

## Your assignment — implement Step 1 only

Build the **smallest usable, tested Python interface** connecting a discrete outer-loop hardware selection to a future black-box inner-loop simulator. The real inner-loop simulator is delegated to teammates and may not exist here yet. Create a deterministic mock implementation that exercises the interface now. **Do not implement an optimizer yet.** The outcome should be a teammate-readable API contract plus a working demonstration where a sample hardware design is built/resolved, passed to an evaluator, and produces structured results that can later be used by random, evolutionary, or Bayesian optimizers.

### Project-specific scope decisions you must honor

- MVP quadrotor: fixed four-rotor **X** configuration; four identical propulsion units.
- The first design vector uses only **three catalog IDs:** `propulsion_pair_id`, `battery_id`, `frame_id`. A propulsion pair is one **compatible motor + propeller** combination, not two independently optimized variables.
- ESCs are **not** independent optimization variables at this stage. An ESC can be fixed/bundled with the propulsion pair, with any included mass/cost/limits accounted for. Compute and sensors are fixed/non-optimized; if present in a mock, state explicitly whether their mass, power, and cost are included. Do not introduce sensor-dependent flight behavior now.
- Discrete frame selection only. Continuous arm length/material-strength/structural optimization and alternative rotor arrangements are future work.
- Keep the entire outer-core **plain Python**, with no ROS, Gazebo, Isaac, PX4, GUI, or 3D rendering imports/dependencies.
- Return **separate raw metrics**, not only a scalar reward. Preserve status and meaningful failure reasons for later feasibility handling.
- All sample parts and mock performance numbers are **synthetic illustrative data**, not real hardware specifications or validated flight physics.

## Required work

### 1. Define typed models / serializable contract

Use straightforward Python 3.11+ dataclasses (or another lightweight typed approach only if the repository already uses one). Define and document the following concepts; exact file layout can follow repo conventions:

- `CandidateDesign`: immutable selection of `propulsion_pair_id`, `battery_id`, `frame_id` (string IDs). Avoid storing numeric array positions as part identity.
- `MissionSpec`: minimally `task_id`, `environment_id`, payload and budget/constraint parameters, and any evaluator/inner-loop settings needed by the seam. Use explicit SI units and avoid hardcoding one mission into the interface.
- `ResolvedVehicle`: an assembled physical parameter object for the simulator boundary. Start with `total_mass_kg`, an explicit inertia representation (`inertia_diagonal_kg_m2` is sufficient for the stub), thrust limit in newtons, battery energy in Wh, basic electrical/geometry properties as useful, fixed avionics assumptions, cost breakdown, and component IDs. Do not pretend the mock values reflect a real drone.
- `EvaluationRequest`: contains candidate and/or resolved vehicle, mission, random seed, fidelity/backend tag, protocol/schema version, and inner-loop settings. Ensure all inputs needed to reproduce an evaluation can be represented.
- `EvaluationResult`: `status` (e.g., `ok`, `infeasible`, `timeout`, `failed`), raw `metrics` with **named units** (`time_s`, `energy_wh`, `cost_usd`, `mass_kg`, task success), `constraint_violations` with one documented sign convention (recommend `g(x) <= 0` is feasible), structured `failure_code` and readable `failure_message`, provenance (IDs/seed/backend/version), and optional artifacts/diagnostics.

Be precise about **evaluation status vs mission success**: the evaluator can execute successfully while the drone fails the task. Avoid silently reporting failures as a numeric reward. Include clear validation for invalid IDs, nonphysical values, and malformed results. Keep serializing/deserializing the API to JSON easy and demonstrate that round-tripping works; include a `schema_version` so we can evolve the boundary with the inner-loop team.

### 2. Define the replaceable evaluator interface

Provide a minimal evaluator `Protocol` or abstract base class with a typed method along the lines of:

```python
class TaskEvaluator(Protocol):
    def evaluate(self, request: EvaluationRequest) -> EvaluationResult: ...
```

A future `RealSimulatorAdapter` must be able to implement the same interface without changing the hardware/optimization core. Keep vehicle assembly (`CandidateDesign` + catalog -> `ResolvedVehicle`) conceptually separate from the task evaluator. Document which layer checks static compatibility and which checks simulator-specific mission feasibility.

### 3. Add a tiny synthetic fixture and deterministic mock evaluator

Provide only enough fixture data to prove the contract: e.g., **2 compatible propulsion pairs, 2 batteries, 2 frames**. Treat four identical propulsion units as one choice. A very small in-code fixture or tiny YAML/JSON file is fine; do **not** build an exhaustive catalog or scrape real parts in Step 1.

Implement a `MockTaskEvaluator` with a simple, deterministic, explicitly documented toy score. It should return plausible-shaped but **synthetic** independent metrics such as flight time and energy plus mass/cost and relevant constraint diagnostics. It should meaningfully vary with at least propulsion, battery, and frame properties, and remain deterministic for a fixed request/seed. Do not overengineer detailed aerodynamics, trajectory optimization, motor models, sensor physics, or stochastic processes in the mock.

Include **one controlled infeasible example** (e.g., inadequate thrust margin or budget violation). It must produce an understandable `infeasible` result with a stable failure code and violation detail rather than crash. Unknown catalog IDs should be rejected clearly at the builder/validation boundary. Unexpected evaluator errors can be surfaced as `failed` with diagnostics; do not silently mask programming errors.

### 4. Add one runnable end-to-end demonstration

Create a minimal executable module or script that:

1. Loads the tiny synthetic fixture.
2. Builds a valid `CandidateDesign` into `ResolvedVehicle`.
3. Constructs a `MissionSpec` and an `EvaluationRequest`.
4. Calls the mock through the common `TaskEvaluator` interface.
5. Prints or saves a readable JSON result with **time, energy, mass, cost, status and failure information**, not merely a weighted reward.
6. Demonstrates an infeasible design and its machine-readable failure reason.

Choose a simple command compatible with the existing package layout (for example, `python -m task2drone.demo`); document the exact commands to install and run it. The code should run headlessly in a normal Python environment.

### 5. Add tests and API documentation

Use `pytest` (if not already present, add it as a lightweight development dependency) to cover at least:

- Valid candidate/mission/request -> structured result with documented units and expected fields.
- Same request/seed -> identical mock metrics and statuses.
- Choice changes (different propulsion, frame, or battery) can affect derived properties/score.
- An infeasible vehicle returns `status='infeasible'` with nonempty failure code and signed constraint violations.
- Missing/invalid component IDs are handled explicitly.
- JSON serialization round trip of the relevant public contract.
- The mock implements the evaluator interface and can be replaced without editing callers.

Write a short `docs/simulator_contract.md` or equivalent documenting: field definitions and units, sample JSON request/result, sign conventions, status/failure semantics, ownership boundary, and **open questions to confirm with the inner-loop team**. In particular, list uncertainties about full inertia, thrust/torque curves, whether the inner loop expects component IDs or resolved physics parameters, stochasticity, solver timeouts, objective interpretation, and artifact paths. Do not invent answers to those unresolved integration questions.

## Explicitly out of scope for this Codex run

**Do not** implement random search, GA/NSGA-II, Optuna/TPE, exhaustive search, Pareto plotting, surrogate models, caching, database persistence, a large catalog, real manufacturer data, RRT/path planning, ROS integration, GUI, Streamlit, detailed simulator physics, continuous frames, ESC search, or sensor selection. Those belong to later milestones. Do not install heavyweight robotics/optimization frameworks to complete a simple contract and mock.

## Quality and integration expectations

- Start by summarizing the repository's current structure and any compatible existing abstractions you found. Reuse them where sensible instead of duplicating code.
- Make **actual code changes**, not only a design document; keep them small and reviewable.
- Avoid breaking existing modules or altering teammates' simulator work. If you encounter a conflicting interface, add a small adapter or clearly identify the conflict.
- Keep types readable, data structures serializable, names stable, and units explicit. Use simple dependency injection: callers depend on the `TaskEvaluator` interface, not directly on a concrete simulator.
- Use fixed explicit values in mock fixtures; no hidden global randomness. Do not call network services.
- Run tests and the demo. Fix errors if feasible. Report exact commands executed and results; never claim tests passed unless they were actually run.
- Add an `Assumptions / Decisions / Open Questions` section to your final report, especially for the delegated inner-loop contract.

## Acceptance checklist (do not finish before checking)

- [ ] Candidate design selects a **motor+prop pair**, one battery and one discrete frame.
- [ ] Minimal physical vehicle builder produces a typed, documented `ResolvedVehicle`.
- [ ] Black-box evaluator can be swapped by implementing one protocol.
- [ ] Result includes separate metrics and status, constraints, failures and provenance.
- [ ] At least one feasible and one infeasible synthetic example run end-to-end.
- [ ] Public request/result can be serialized to JSON and parsed back.
- [ ] No GUI/ROS/real simulator/optimizer dependencies were introduced.
- [ ] Tests and demo were executed and actual outcomes reported.
- [ ] Short teammate-facing contract explains unresolved fields and future replacement path.

## Final Codex response format

Once complete, report:

1. **What was implemented** (briefly) and file tree of changed/added files.
2. **How to run** demo/tests (copy-paste commands).
3. **Actual test outcomes** and sample metrics/failure output.
4. **Assumptions or deviations** made because of the existing repo.
5. **Contract questions for the inner-loop team**.
6. **The next milestone**, which is a small catalog + compatibility/feasibility checks + random-search baseline—not more features in this run.

Your goal is to leave a **small, reliable vertical slice** on which multiple future discrete optimization algorithms can be compared without refactoring the simulator integration.
