# Task2Drone — Master Goal and Engineering Roadmap

**Project:** Task-Driven Drone Co-Design Platform
**Course:** CMU 16-362, Mobile Robot Algorithms Laboratory
**Document role:** Persistent project context for Codex and contributors
**Status:** Exhaustive/random/evolutionary outer optimizer connected to Alan's MuJoCo simulator; hardware-specific controller/trajectory tuning, audited payload/opening sweeps, frozen physical-uncertainty tests, independent robust retiming and complete pickup/delivery/return are implemented. A sourced 27-combination EMAX/Tattu catalog remains partly assumption-based. Cave sensor/compute co-design is being evaluated with measured mapping/planning and separate native verification. This is a simulation-only project; physical calibration is future work.

> **How to use this file:** Read it before making architectural decisions. It describes where the project is going. [`promt.md`](./promt.md) records the original Step 1 assignment. The subsequent user instruction authorizes progressing to a completed outer optimizer, including at least exhaustive and evolutionary optimization. The implementation roadmap and current status are below; keep changes local until pushing is explicitly authorized.

**Latest user scope (2026-11-27):** This is a **simulation-only** project, with no
physical hardware or measured flight logs. The presentation is in about a week,
assume a 10-minute talk; evidence is iterative. Improve hardware-specific inner
controller/trajectory optimization, rerun the payload/gap sweep, then commit/push
the checkpoint. Continue the four simulation priorities (model verification and
sensitivity, stronger behavior, delivery, independent validation) toward a
presentation-ready evidence package. Physical calibration/sim-to-real remain
future work, not prerequisites for this presentation. Pushes on the current
feature branch are now authorized; prior no-push instruction is superseded.

**Additional authorized scope:** After this checkpoint, develop the simulation
suite in depth and breadth, including cave navigation and inspection in low light,
with sensor/compute hardware choices (2D/3D lidar, depth and thermal), actual
measurement processing/mapping/planning, and environment/task-dependent search.
This supersedes the original MVP's sensor restriction for the new cave adapter;
preserve the original racing contract and clearly state each model's fidelity.

**Joint-tuning checkpoint:** The 25-cell, 675-candidate sweep is complete with
6,048 physics tuning rollouts and 16 directly reproduced feasible winners. The
equally tuned baseline shows median nominal hardware benefit 4.82%, but selected
96-proposal refinements still improve lap times, especially heavy/narrow cases.
These are bounded-search results, not converged continuous optima. Audited raw
data and figures are in `results/joint_tuning_v1` and `results/joint_refinement_v1`;
see `docs/joint_tuning_experiments.md`. Independent disturbances and complete
delivery remain next. The expanded regression suite has 160 passing tests.

## 1. The project in one paragraph

Task2Drone is a modular **task-driven multirotor hardware/behavior co-design framework**. Instead of fixing a drone platform and optimizing only its flight, the user defines a mission and constraints; the outer loop chooses a buildable hardware configuration from a discrete component catalog; a vehicle builder converts that choice into physical properties; and an inner-loop planner/simulator optimizes or evaluates the vehicle's mission performance. Measured results feed back to the outer loop. Ultimately, we want to find and explain **different hardware choices for different tasks and budgets**, and compare co-design against a conventional fixed-hardware baseline.

Initial demonstration: **racing / minimum-time quadrotor mission**, with energy use, cost, mass, safety and feasibility also tracked. Mapping/localization, environment-dependent sensor selection, and payload delivery are subsequent extensions—not requirements for the first implementation.

## 2. System architecture and ownership boundary

```text
Mission + environment + budgets / objectives
                   |
                   v
         Outer hardware optimizer       <-- THIS WORKSTREAM
                   |
         Catalog design choices
                   v
       Hardware / vehicle builder       <-- THIS WORKSTREAM
       (mass, inertia, thrust, energy,
        geometry, limits, cost)
                   |
                   v
       Inner planner / simulator        <-- DELEGATED WORKSTREAM
       (trajectory, controller, task)
                   |
                   v
   Structured evaluation result
 (time, energy, feasibility, failures,
  physical metrics, optional artifacts)
                   |
                   +----> outer-loop feedback / logging
                   |
                   v
       Best designs / Pareto set,
       bill of materials + plots
```

**Architecture rule:** Treat the inner optimizer/simulator as a **black box behind a stable Python interface**. Nothing in the outer-loop core should import ROS, Isaac, Gazebo, PX4, or an inner-optimizer implementation. An adapter can be added later if necessary. Optimize the design **between simulator calls**, not inside the simulator.

## 3. Current decisions from the project notes

These are the working implementation assumptions; they intentionally narrow the broader project proposal.

1. **Python-first and headless.** Use a small Python package, command-line entry points, and structured results. No GUI or ROS requirement for the MVP. A Streamlit dashboard or simulator visualization is optional later.
2. **Fixed four-rotor X-style quadrotor topology in v1.** Four identical motors and four identical props. Alternative topologies (deadcat, H-frame, extra motors) are future extensions.
3. **Choose motor and propeller as a compatible propulsion pair.** A single `propulsion_pair_id` is the initial design variable. Do **not** optimize arbitrary motor and propeller IDs independently and generate impossible combinations.
4. **Primary adjustable hardware initially:** `propulsion_pair_id`, `battery_id`, and `frame_id` (frame is a discrete catalog choice for now). These determine mass, inertia, available thrust, power/energy behavior, and geometry.
5. **Do not optimize ESC, compute, or sensors yet.** Model the ESC as an included/fixed compatible component of a propulsion configuration, or a fixed accessory required by that configuration; its mass/cost/limits still count where known. Treat compute and sensors as fixed mission payload/avionics, not search dimensions. For a pure mock study, a fixed sensor bundle may have zero **incremental** cost, but do not silently assume it has zero physical mass or power in a real model.
6. **Frame geometry optimization comes later.** A continuously variable X-frame arm length, width, material strength, structural failure/load limits, and weight are interesting extensions, not MVP work. For now, each frame record can expose geometry and inertia properties without making them continuous decisions.
7. **Keep synthetic fixtures and distinguish measured data from assumptions.** The initial fixtures remain for contract/search validation. The additional bench catalog uses exact manufacturer motor/prop static tests and battery records with content-hashed provenance; frame, ESC/prop assembly, inertia, voltage scaling and flight dynamics retain explicit engineering assumptions. See `docs/hardware_catalog.md`.
8. **Preserve raw evaluation metrics, not one opaque reward.** Time, energy, cost, mass, thrust margins, success, safety, and diagnostics should be separable, so we can change objective weights and compute Pareto fronts. Certain changes to the inner objective may still require rerunning the inner solver.
9. **Treat failure information as useful feedback.** A failed simulation should return a stable status/failure code and constraint violations, not a magic scalar penalty. This can later guide feasibility-first ranking, repairing invalid candidates, or learning which hardware substitutions to try. We are not implementing adaptive failure-directed search in Step 1.
10. **RRT is an inner-loop motion-planning tool, not the outer catalog optimizer.** Outer search is a constrained discrete/mixed black-box optimization problem.

### Version 1 decision space

```python
CandidateDesign(
    propulsion_pair_id="pair_...",
    battery_id="battery_...",
    frame_id="frame_...",
)
```

The catalog entry for a propulsion pair represents one type of motor + one compatible propeller for **each of four rotors**; document whether it also bundles the matching ESC. Expand the design vector only after the simulator adapter and baseline work end-to-end.

## 4. What the inner-loop team should eventually receive

The outer loop identifies catalog components, and the vehicle builder resolves them into a **simulator-ready physical description**. The precise dynamic model is to be agreed with the inner-loop team; a useful preliminary schema includes:

- Vehicle mass in kg, inertia (full `3×3` or diagonal with an explicit convention) in kg·m², center of mass in body coordinates, frame/arm geometry in m.
- Per-rotor or total thrust limits in N; optionally thrust/torque/power curves or empirical maps rather than a single ideal thrust value.
- Battery energy in Wh, nominal voltage in V, current/power limits, and electrical assumptions; other vehicle/avionics power draw.
- Cost breakdown in USD, propulsion/battery/frame IDs, and simulator model/version information.
- Mission/environment specification, objectives, hard constraints, inner-loop settings, and random seed.

**Current contract decision:** The outer core sends resolved parameters and component IDs in `EvaluationRequest` and consumes `EvaluationResult` through `TaskEvaluator.evaluate`. Body axes are forward/right/down; inertia is currently diagonal about a centered COM. Backend tags are versioned. Adapters can translate this chosen interface into simulator-specific inputs later. The outer implementation does not wait for inner-team field decisions, and the mock does not establish real aerodynamic accuracy or simulator integration. See `docs/simulator_contract.md`.

## 5. Output and feasibility philosophy

The evaluator returns an `EvaluationResult` with structured fields rather than only a `reward: float`:

- **Status:** evaluator completed, rejected an infeasible case, timed out, or failed unexpectedly.
- **Metrics with units:** `time_s`, `energy_wh`, `cost_usd`, `mass_kg`, task `success`, and other task-specific measurements when available.
- **Constraint violations:** a documented sign convention, ideally `g_i(x) <= 0` for feasible constraints; static checks and simulator-derived violations are distinguishable.
- **Failure details:** a stable machine-readable `failure_code`, a readable explanation, and optional diagnostic artifacts. Do not discard failed candidates.
- **Provenance:** candidate ID/hash, mission/environment ID, simulator version, seed, inner-loop settings, model fidelity, and runtime.

Separate **cheap deterministic screening** (e.g., physical clearance, nominal voltage compatibility, budget, takeoff mass, hover thrust margin) from **expensive simulated task performance**. Cache identical evaluations based on all inputs that can change results. For stochastic evaluators, use repeated/held-out seeds when judging finalists.

### Objective strategy

First establish one simple, interpretable experiment: **minimize lap time** subject to cost, energy, actuator, and safety constraints. Preserve raw metrics. Later compare multiobjective search over time and energy (and optionally cost), showing a **Pareto frontier**. Never compare algorithm quality with inconsistent evaluation budgets or hidden constraint handling.

## 6. Algorithms we eventually want to compare

| Method | Intended role | When to implement |
|---|---|---|
| Exhaustive enumeration (when tractable) | Ground-truth optimum/front on tiny synthetic space | Implemented, with explicit completeness/proof reporting |
| Random search | Mandatory, fair baseline | Implemented, uniform sampling without replacement |
| Discrete local search / simulated annealing | Optional intuitive baseline | If time permits |
| Categorical evolutionary algorithm | Primary black-box categorical search | Implemented: tournament selection, uniform crossover, per-gene mutation, elitist survival and immigrants |
| Mixed-variable Pareto / NSGA-II-style search | Multiobjective tradeoffs | After single-objective search is validated |
| Optuna TPE | Optional model-based / sample-efficient contender | After evaluating the implemented methods on meaningful simulator costs |
| SMAC / ConfigSpace, surrogate BO, CP-SAT | Research/extensions for conditional search or analytical feasibility | Later, only if justified |

**Comparison requirements:** same catalog, evaluator, tasks, constraints, unique expensive evaluation budget, and multiple optimizer seeds. Record time-to-first-feasible, feasibility rate, best-feasible objective vs evaluations, Pareto/hypervolume where applicable, wall time, cache hits, and representative BOMs. Include **fixed hardware vs hardware+inner optimization** as a central project comparison.

## 7. Intended course-project demonstrations

Core goal: show at least one complete racing task, compare optimized hardware+trajectory/controller against a fixed-hardware baseline, and show the effect of changing the budget on hardware choices and mission performance. Desired plots include:

1. Best lap time (and energy/success) for fixed vehicle, control/trajectory-only, and full co-design.
2. Cost versus lap time and/or energy Pareto frontier across budgets.
3. Optimization convergence against **unique simulator evaluations**.
4. Selected BOM with propulsion/battery/frame choices and cost/mass/power breakdown.
5. An illustrative trajectory or inner-loop artifact if the delegated simulator supplies one.

Optional extension: environment-specific sensor selection for mapping/inspection, **after** the real simulator supports sensor-dependent behavior. Avoid claiming sensor co-design without modeling how sensing changes task performance.

## 8. Milestones, completion criteria, and remaining work

| Step | Deliverable and completion criteria | Current status |
| --- | --- | --- |
| 1. Contract and running seam | Typed models, JSON round trips, independent builder, replaceable evaluator, valid/invalid examples and tests | Implemented |
| 2. Search-ready hardware/evaluation layer | Tiny + 64-combination synthetic study catalogs; compatibility and static screening before backend calls; full-request caching; complete trial logs and BOMs | Implemented |
| 3. Baselines and exact reference | Exhaustive enumeration and uniform random search; named metric objectives; explicit truncation/proof status; reproducible CLI and tests | Implemented |
| 4. Evolutionary outer optimizer | Categorical genetic search; feasibility-first ranking; elitist survival; bounded duplicate handling; configurable population/mutation/generations; shared backend-call budget | Implemented |
| 5. Reproducible comparison harness | Independent algorithm caches; multiple optimizer/evaluator seeds; budget sweeps; fixed-hardware comparison; separately billed oracle and held-out finalist validation; convergence/Pareto/BOM artifacts | Implemented against synthetic mock; algorithm comparisons do not establish real flight performance |
| 6. Inner simulator adapter | Implement the chosen Python protocol; map physical fields/settings, stable errors and replay artifacts; pass contract tests | Implemented for MuJoCo 4.0.0: measured ordered laps, exact aggregate mass/inertia, gate collisions, reference-pace grid and winner replay; seed is recorded but currently deterministic |
| 7. Physics experiments and model calibration | Replace synthetic catalog/power proxy with measured compatible configurations; confirm physical bounds; run fixed-hardware vs co-design with equal expensive budgets; validate finalists on independent conditions; produce course results | Eight-design synthetic comparison and 27-combination bench-informed budget/course/payload matrix completed; pace sensitivity documented. Calibrated flight/current/drag models, stronger inner optimization and disturbed held-out validation remain |
| 8. Optional algorithm extensions | Dedicated NSGA-II-style multiobjective search and/or TPE if justified by experiment needs; fair budget/seed comparisons against current methods | Planned extensions; current Pareto analysis reports visited feasible designs, not a dedicated Pareto optimizer |
| 9. Optional hardware/UI extensions | Continuous frames, alternate topologies, environment-sensitive sensor choice, GUI/ROS adapters | After reproducible real results and explicit scope expansion |

**Definition of the completed single-objective outer optimizer:** choose catalog hardware, build/screen it, call any compatible evaluator, rank only valid successful mission results by a named metric, obey a unique uncached evaluator-call budget, preserve all failures, and emit reproducible selection/progress/BOM/comparison artifacts. The current implementation covers this flow, including MuJoCo integration. Completing the overall project additionally requires calibrated models and the broader evidence in Step 7; a tiny simulated catalog study does not substitute for those results.

**Experiment policy:** Minimize `time_s` by default; `energy_wh` and `cost_usd` are supported alternative scalar objectives without discarding raw metrics. Separate optimizer seeds from evaluator seeds. All configured evaluator seeds must succeed for a candidate to be feasible; rank feasible candidates by their mean objective. Cheap build/static rejections and cache hits consume no backend-call budget. Each uncached seed is one expensive call; do not begin a repetition batch that cannot fit. Compare algorithms with independent empty caches and the same cap; baseline/oracle/held-out validation costs are separately reported. A full finite enumeration proves an optimum only for that catalog/model/seed set and only if backend failures/timeouts leave no unknown outcomes.

See [`docs/outer_optimizer.md`](./docs/outer_optimizer.md) for commands, algorithms, file formats, and adapter instructions.
See [`docs/mujoco_integration.md`](./docs/mujoco_integration.md) for physics evaluation, baseline results, replay commands and limitations.

## 9. Engineering principles for contributors / Codex

- Read the repository before creating or renaming files; preserve existing working code and conventions.
- Favor standard Python types, clearly documented SI units, simple seams, and tests over a large framework.
- Keep the outer-loop optimizer and simulator adapter separate so the delegated team can replace one without rewriting the other.
- Label all synthetic data and mock physics. Do not claim they represent real UAV performance.
- Prefer implementation and test evidence to architecture-only diagrams.
- Ask only if an architectural conflict blocks a meaningful implementation; otherwise make the least-assumptive choice, note it, and continue.
- The original Step 1 scope is complete. Exhaustive/random/evolutionary optimization and supporting experiments are now authorized. Keep GUI/ROS, real trajectory simulation, a full manufacturer database, and sensor optimization outside this outer-loop implementation.

## 10. Relevant project material

- Working optimization notes: [Task2Drone — Outer-Loop Hardware Optimization](https://docs.google.com/document/d/1nTj0tKdnCB5jQ-BpyzF78HtFFgUlrs12_8wZt1usiKM/edit). The user's inline annotations about motor/prop pairing, sensors, ESCs, frame extensions, and failure reasons take precedence over the older illustrative search-space examples.
- `Task2Drone_Codesign_Project_Proposal.docx` — project motivation, modular architecture, discrete component catalog, inner/outer loops, racing baseline and planned evaluations.
- `16362 - Project Proposal.pptx.pdf` — system diagram and evaluation plan; the semester MVP centers racing, BOM choice, cost-versus-lap-time, and fixed-vs-co-designed comparisons.

This file is intentionally self-contained so Codex can make progress even if the linked documents are not available in its environment.

## 11. Course-goal completion checklist after simulator integration

- [x] Stable candidate/vehicle/request/result contract and compatible propulsion-pair choices.
- [x] Exhaustive, random and categorical evolutionary search through one evaluator.
- [x] Cheap feasibility, reproducible budgets/seeds, request caching and complete failure logs.
- [x] Alan's simulator connected, with exact resolved mass/inertia and ordered gate-lap scoring.
- [x] Exhaustive/evolutionary physics runs and a reproducible winning-flight video/viewer artifact.
- [x] First three-arm comparison: fixed hardware/fixed reference, fixed hardware/optimized reference pace, and hardware/pace optimization.
- [ ] Replace synthetic parts and power proxy with measured motor/prop/battery data and validated electrical/drag assumptions.
  - [x] Add sourced static motor/prop maps and battery capacity/mass/C-rating records, explicit assembly assumptions, and versioned model identity.
  - [ ] Validate voltage scaling, connector/current limits, in-flight power/drag, inertia and actuator dynamics against measured hardware.
- [x] Extend/replace the fixed-gain, finite pace-grid inner loop with bounded hardware-specific behavior optimization; preserve equally capable fixed-hardware baselines.
  - [x] Implement bounded joint hardware-specific gain, gate-aware timing and gate-preserving path optimization, complete proposal logs and selected-plan replay. See `docs/inner_optimization.md`.
  - [x] Complete full tuned sweeps and larger-cap sensitivity; retain appropriately scoped optimality claims. Same-budget detailed gain/path ablations remain an additional experiment.
- [ ] Run a documented mission/budget/algorithm matrix with common budgets, multiple optimizer seeds and independent disturbed/held-out validation. Repeating deterministic simulator seeds alone does not establish robustness.
  - [x] First live bench-catalog matrix: 36 searches, 12 full reference enumerations, 3 budgets, 3 courses plus payload ablation, and finer-pace finalist sensitivity. See `docs/bench_experiments.md`.
  - [x] Validate frozen finalists on 20 common disturbed draws plus physics/stress checks; then train conservative retiming on separate scenarios and score on a fresh held-out split. See `docs/validation_experiments.md`.
- [ ] Demonstrate meaningful task/budget-dependent hardware selection and quantified co-design benefit that survives controller refinement and independent validation.
  - Bench and joint studies show different budget/course/payload BOMs. Nominal gains do not uniformly survive physical uncertainty: independently trained retiming reveals reliability/time/energy trade-offs, with no universal hardware winner. The pulled reliability study covers all 20 eligible designs at 0.3 kg / 0.50 m and retains a 13-way training tie; the retimed nominal winner finishes 38/40 fresh draws. See `docs/reliable_hardware_experiments.md`. Wider task coverage and uncertainty-aware path/gain training remain open.
- [x] Produce traceable simulation time/estimated-energy/cost plots, convergence, BOMs, representative trajectories and a reproducible presentation evidence package. Physical calibration is outside this simulation-only scope.
- [ ] Reconcile these acceptance criteria with the original course proposal if it becomes available. The referenced proposal DOCX and proposal slides are not present in this checkout; `../../dronecodesign.pdf` is a background research paper, not that proposal.

Physical construction/sim-to-real, PPO and continuous geometry are not required
for this simulation-only presentation. The user explicitly authorized the new
cave/sensor extension after the core work; it supersedes the original sensor
restriction in sections 3 and 9 for the new adapter. A full configuration GUI
and actual onboard learned perception remain later work.

## 12. Application extension selected 2026-11-27

The user selected **payload delivery through a narrow passage**. Current precursor:
centered passive payload plus a technical figure-eight with one 0.43 m square
opening, using common geometry for reference, collision checking, scoring and
replay. Complete delivery is now implemented: pickup/dwell, centered rigid cargo
attachment, loaded carry through gates, delivery/dwell, detachment and return
hover/dwell. Two full-catalog transfer studies and six frozen one-factor checks
are archived in `results/delivery_v1`; see `docs/delivery_experiments.md`.
Off-center/cable dynamics, route alternatives and wider disturbed validation
remain open. See `docs/payload_delivery.md` for the staged plan and
ownership boundary. Preserve fixed mission requirements; do not force hardware
differences by changing the required payload or tuning physical assumptions.

The payload/opening sweep is implemented in `task2drone/payload_gap.py`. Canonical
`technical_gap_v1:<width>` IDs reconstruct the same square opening in reference,
collision checking, scoring and fresh-process replay. The first 25-cell experiment
fully enumerated the 27-design catalog at each payload/width pair; 16 cells were
feasible and 9 had no success under the tested model/controller/grid and mission
limits. Exact winner maps include practical near-ties and empty/unknown status.
See `docs/payload_gap_experiments.md` for measured limits, outputs and commands.

## 13. Broader platform goals and readiness gates

The user also requested a roadmap toward configurable environments, onboard
sensing/lighting-dependent hardware selection and heterogeneous drone teams.
These are explicitly planned research extensions, not completed capabilities or
new requirements silently added to the original single-drone MVP.

| Stage | Remaining work / completion evidence |
|---|---|
| Trustworthy single-drone co-design | Calibrated/bounded power, voltage/current, drag, inertia and actuators; stronger equal-capability inner optimization; disturbed held-out tests; meaningful hardware benefit or an honest near-tie result. |
| Delivery mission | Pickup/delivery/dwell/return criteria; payload shape, attachment and COM/inertia transitions; complete-flight energy and reserve; route-versus-hardware experiments. |
| Configurable tasks/environments | Versioned TaskSpec/EnvironmentSpec/ObservationSpec/ActionSpec; geometry/units/constraint validation; job progress/cancel/resume, outputs and replay. A thin inspector/configuration UI can proceed before a full 3D editor. |
| Onboard perception and training | Sensor/estimator-driven behavior instead of simulator-state access; explicit observation boundary and noise/latency/compute model; declare whether privileged teachers/critics are allowed during training; equal training budgets or held-out hardware-conditioned policies. |
| Lighting and sensor/compute co-design | Sensor bundles alter observations and mass/power/cost; calibrated exposure/noise/dropout and controlled lighting; held-out layouts/lighting, estimation/latency and mission-success measurements. |
| Cooperative transport and fleet design | Coupled payload/attachment/cable dynamics, load sharing and collisions; team contract/fleet budget; validated state-feedback baseline before decentralized policies and heterogeneous hardware search. |
| Role specialization | Hidden information worth gathering, communication costs and shared mission utility; compare homogeneous/assigned-role/full-map baselines and scout/communication/identity ablations. If two drones are both required to lift continuously, use staged scouting or a third scout. |

See `docs/research_roadmap.md` for sequencing, primary research context and
concrete evidence needed at each stage. Keep the current outer/inner adapter
boundary so sensing, rendering, policies or fleet dynamics can change without
rewriting the catalog search.

## 14. Overnight simulation-suite checkpoint

The racing CLI exposes joint tuning for exhaustive and evolutionary search,
preserving the same per-design behavior protocol for fixed hardware. Frozen
physical validation and independent retiming are in `results/validation_v1`;
a fresh-contact audit replays 245 distinct flights covering 253 archived
successes without changing any lap time, energy or gate sequence. Complete
pickup/delivery/return and payload mass/collision transitions are in
`results/delivery_v1`.

The new cave catalog includes 2D/3D lidar, depth and thermal, plus installed
compute, mass/power/cost penalties. V3 uses measured occupancy and imager
coverage, reachable exploration, bearing-directed approaches and guarded
sub-voxel return recovery. Four shared behaviors × three training noise seeds
produce 3,456 rollouts across 384 candidate trials and four task/light cases.
All nine selected nominal routes pass separate native MuJoCo state-feedback
verification. See `docs/cave_experiments.md`, `results/cave_v3/inspector.html`,
the native MP4s and decoded BOMs.

Independent V3 validation preserves all 148 new rollouts. Both selected passage
designs complete 8/8 reserved cases, bright-search winners 6/8, 6/8 and 3/8,
dark-search winners 3/8, and vertical winners 4/8. These are conditional model
results, not deployment probabilities. V2's failed search validation remains
archived with its source snapshot as development evidence. Optical/thermal
recognition and localization are still surrogates, and native route verification
does not close the sensor loop.

Next priorities: train over layout/estimation uncertainty and clearance for the
full hardware catalog; integrate actual estimation and raw sensing with native
control; extend delivery/energy/geometry tasks; then a configuration editor and
coupled multi-drone load sharing. `docs/next_experiments.md` records the readiness
gates. This checkpoint supplies presentation evidence; the project is ongoing.

## 15. Cave flight-path repair, 2026-11-28

Native cave execution now removes redundant grid points within a measured-free
corridor and follows C2 quintic curves with shared through-velocities. Required
inspection and turnaround poses remain stops. Speed/acceleration are bounded;
unknown space cannot certify a shortcut. Heading changes are limited to 1 rad/s
instead of snapping at the racing controller's velocity threshold. Native
scoring also rejects more than 5 cm of midflight tracking error.

The paired nine-route comparison and two new native videos are in
`results/cave_path_improvement_v3`. The first smoothing attempt exposed large
heading-induced overshoots; its raw evidence is preserved separately in
`results/cave_path_development_v1`. See `docs/cave_path_improvement.md` for
measured results and reproduction. Historical hardware rankings, fast-model
sensor-policy results and held-out failures remain unchanged. This is better
native route execution, not a closed-loop native sensing/SLAM implementation.

## 16. Live MuJoCo cave co-design, 2026-12-02

The live cave backend runs the plant, ranging, modeled imager, estimation,
continuous exploration and trajectory tracking in one MuJoCo evaluation.
It starts with the entry pose and an unknown map. The onboard planner samples
real-valued waypoints in the observed corridor, builds bounded C2 legs,
and returns using observed breadcrumbs. Terrain and marker truth stay on the
acquisition and scoring side of the adapter. The estimated arrival determines
when the flight stops. The scorer then checks the actual terminal pose.

The deep shaft and branching caves use seeded geometry. All 324 combinations
of motor/propeller, battery, frame, sensor stack and compute tier are checked
per condition. Admitted builds receive the same pair of behavior settings and
training layout/noise pairs. The frozen winners fly reserved geometry and noise
draws. See [the native experiment](docs/cave_live_experiments.md) for the new
figures, FPV and range view, and archive commands. This new fidelity still
models recognition and odometry. It remains separate from the earlier
fast surrogate and the saved-route native replays.

[The cooperative experiment protocol](docs/multi_drone_experiment_protocol.md)
defines the next coupled-plant verification, shared-load baseline and
scout/communication comparisons. The fleet contract retains the same
separation between hardware search and the simulator.
