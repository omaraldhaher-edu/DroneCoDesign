# From the current co-design prototype to sensing and cooperative missions

This roadmap follows `master_goal.md`. The course-project core and the broader
research platform have different completion gates. A working outer optimizer is
already present; reliable physical conclusions, stronger inner behavior and
independent validation are still unfinished. Sensors, policy learning, fleet
design and a full environment editor are proposed extensions, not implemented
capabilities. The original proposal DOCX/slides are still absent, so reconcile
final course requirements when they become available.

## 1. Establish a trustworthy single-drone result

| Work | Why it remains | Evidence needed before wrapping this stage |
|---|---|---|
| Physical/electrical calibration | Motor/prop tests are static; voltage scaling, frame/ESC/prop assembly, inertia, drag, motor lag and yaw torque retain assumptions. Cell C-rating is not measured harness/connector capability. | Versioned measured or defensible parameter bounds; hover/power/thrust/dynamic checks; sensitivity to voltage, mass, lag and drag; limitations separated from measured claims. |
| Stronger inner optimization | Current fixed gains and finite pace grid can make a heavier battery/frame win through tracking behavior. The earlier coarse budget advantage shrank from about 31% to 4% between refined finalists. | Same trajectory/controller optimization capability for every hardware candidate and fixed-hardware baseline; finer-grid/convergence checks; objective-aware behavior selection for time versus energy. |
| Actual delivery | Current payload is centered passive mass on a gate lap. | Pickup, dwell, delivery, return and reserve conditions; payload collision shape, attachment and COM/inertia changes; verified phase transitions and explicit task failures. |
| Robust comparisons | Current physics is deterministic; optimizer seeds measure search variability only. | Exhaustive reference where tractable; random and evolutionary baselines with equal unique-call caps and several optimizer seeds; disturbed/held-out scenarios, success intervals and training costs where applicable. |
| Scientific deliverables | Exact winners may differ by milliseconds, with many practical ties. | BOMs, raw trajectories/failures, time/energy/cost frontiers, convergence, feasible boundaries, sensitivity/ablations and reproducible commands/model/source versions. |

Proposed core finish gate: show a task or budget change producing a useful
hardware tradeoff that survives inner-solver refinement and held-out conditions,
against an equally capable fixed-hardware baseline. If hardware choices are
effectively tied, report that result rather than tuning assumptions to force a
story. NSGA-II, continuous frames and more algorithms are optional until a
research question requires them.

## 2. Stabilize task and environment configuration; then add the interface

A thin result inspector/configuration form can be useful soon. A full environment
editor should use the same validated data path as headless experiments, so UI
inputs cannot silently differ from training or evaluation.

Recommended contracts, with explicit versions and content hashes:

- `TaskSpec`: objectives, required payload, phase success criteria, budgets,
  mass/current/energy limits, reserve and deadlines.
- `EnvironmentSpec`: geometry, obstacles/gates, routes, start/delivery locations,
  disturbances and reproducible randomization. Today's canonical parameterized
  gap environment is a narrow first step, not this complete schema.
- `ObservationSpec` and `ActionSpec`: what each controller can actually observe,
  coordinate frames, units, sampling rates, latency and commands.
- `EvaluationSpec`: fidelity, solver/training budget, seeds, model versions,
  success metrics and artifact locations. Include actual propulsion curves in
  the portable vehicle schema rather than relying only on the current registry.

Build order: validated JSON + CLI → saved task/environment presets → queue,
cancel/resume and partial results → plots/BOM/replay inspector → simple scene
editor. A user should be able to draw a passage, specify a load and budget,
inspect infeasibility reasons and replay a winner. Keep optimizer and simulator
behind the existing adapter boundary. Select a rendering/frontend stack only
when these requirements are stable; the current engine already supports cameras
and interactive scene inspection, but rendering alone is not sensor calibration.
[MuJoCo visualization documentation](https://mujoco.readthedocs.io/en/stable/programming/visualization.html).

## 3. Make sensing change task performance before optimizing sensors

Today's controller reads simulator state; replay's FPV view does not make it a
vision-controlled drone. First implement a sensor/estimator/controller path and
an observation boundary that prevents hidden state from reaching the policy.

Start with a state-feedback reference, then simulated IMU plus an appropriate
localization source and onboard camera/depth observations. The goal/mission and
known installed hardware may be legitimate policy inputs; perfect global pose,
unseen obstacle positions or future trajectories require explicit authorization
as observations. Log ground truth separately to measure estimation error.
Include sensor noise/bias, sample times, dropout, delay and compute latency.

Two distinct training experiments are possible:

1. **Sensor-only execution:** actor observes onboard measurements/history and
   task information; a privileged critic or teacher may assist training. This
   can bootstrap the first policy, but must be labeled accurately.
2. **Strict observation-only learning:** learning inputs also obey the onboard
   observation boundary. This is a separate, more difficult benchmark. Define
   whether simulator ground truth is permitted solely for rewards/evaluation.

There is relevant precedent for simulation-trained onboard flight using a
privileged teacher and realistic sensory noise; it supports the first approach,
not a claim that strictly sensor-only training has already been solved here.
[Loquercio et al., Learning High-Speed Flight in the Wild](https://arxiv.org/abs/2110.05113).

Training fairness becomes part of co-design. Choose and report either equal
per-hardware training budgets or a shared hardware-conditioned policy evaluated
on held-out hardware. Otherwise a design can win because it received more
training. Cache identity must include policy weights, observation model, training
data/configuration and seeds. Keep optimizer evaluations distinct from training
steps, rendering costs and policy warm starts.

## 4. Lighting-aware sensor and compute co-design

Once sensing drives navigation, expand the design with sensor/compute bundle IDs
whose mass, power, cost and actual observation behavior are modeled. Candidate
attributes can include FOV/resolution/frame rate, noise/exposure response, depth
range/dropout, processing delay and compute power. Pair mutually compatible
sensors and compute; do not optimize decorative camera labels.

Vary lighting independently from geometry/hardware: illumination direction,
shadow/contrast, scene texture and reflectance, motion blur, exposure/noise,
glare or depth failure where the chosen sensor model supports them. Start with
controlled rendering parameters; claims about real lux or low-light performance
need sensor/photometric calibration and real or independently validated data.
Simply darkening rendered images is an ablation, not evidence for a real camera.

Proposed experiment: mission × lighting condition × sensor/compute bundle ×
propulsion/battery/frame. Keep perception/control/training capability comparable;
evaluate success, completion time, total energy including sensors/compute,
localization error, collision/near-miss and latency. Hold out lighting/layouts,
not just random seeds. Optimize expected or worst-case success across a stated
distribution, rather than guessing generalization from one attractive rendering.

This stage may justify a richer renderer or faster sensor simulation, but first
measure whether fidelity or compute is the bottleneck. Preserve the adapter so
changing the sensor/render backend does not replace the outer optimizer.

## 5. Cooperative transport before emergent fleet specialization

Cooperative load carrying is a new coupled physical system. Introduce two
vehicles, a shared payload, attachment/cable or rigid grasp dynamics, load pose,
slack/tension/force limits, robot-robot/payload collisions and formation clearance.
Two individually feasible quads are not sufficient evidence of a feasible team.
Start with a centralized state-feedback transport controller and known geometry;
validate hover/load sharing, maneuvers, attachment failure and passage constraints
before adding learned decentralized behavior. Existing research explicitly models
quadrotor/load/cable coupling and constrained load trajectories.
[Wu and Sreenath, Geometric Control of Multiple Quadrotors Transporting a Rigid-body Load](https://hybrid-robotics.berkeley.edu/publications/CDC2014.pdf).

Extend the contract with a `TeamDesign` containing vehicle selections, a shared
mission/load specification, per-agent observations/actions/communications and
team plus per-agent metrics. Optimize under a **fleet budget** and preserve
agent identity/order symmetry. Start with hand-designed homogeneous and
heterogeneous teams before optimizing larger fleets. The current single-drone
contract remains usable behind its adapter.

Search grows quickly: with the current 27 raw hardware selections, two unordered
vehicles with repetition already give 378 team combinations before adding sensor,
communication or attachment choices (and many are infeasible). Remove duplicate
agent permutations from caches and expand algorithms only when this growth or
evaluation cost justifies it. The outer loop selects team hardware; the inner
planner/controller must actually support behavior allocation for specialization
to be observable.

There is a physical constraint on the proposed scout example: if both vehicles
are indispensable to support the heavy object, neither can leave to scout during
continuous transport. Three useful mission variants are:

- Two drones scout a route first, then both attach and carry; roles change by phase.
- A carrier capable of supporting the object alone plus a separate scout; fleet
  budget trades sensing against lifting capacity.
- Two required carriers plus a third scout, with staging/landing options if useful.

For role specialization to be beneficial, give the team partial knowledge:
occluded obstacles, uncertain clearance or routes that a scout can inspect and
communicate. Charge for time, energy, vehicle cost and communication latency;
reward shared delivery success. Let hardware, information gathering, route and
behavior choices determine the allocation. A reward explicitly naming a scout
or preassigning the role demonstrates role allocation, not spontaneous emergence.

Evidence for emergent specialization: repeated role patterns across seeds and
layouts; contribution and information flow; performance against homogeneous,
hand-assigned and full-map baselines; communication/scout removal and agent-ID
swap ablations. Emergence is an experimental possibility, not a guaranteed
outcome of evolutionary search or multi-agent RL.

## Recommended order

1. Finish payload/gap boundary maps and sensitivity, then calibrate and strengthen
   the single-drone inner optimizer with equal fixed-hardware capability.
2. Complete delivery phases and robust mission tests; stabilize versioned task,
   environment and observation formats. Add a thin local configuration/report UI.
3. Build onboard sensing/estimation and a first observation-based policy. Establish
   training fairness and held-out conditions before sensor hardware search.
4. Run lighting/sensor/compute co-design experiments with calibrated limitations.
5. In a parallel research extension, validate two-drone shared-load physics/control;
   combine with partial observation and fleet optimization for specialization.

This sequence allows useful interactive tools before every research question is
finished, while keeping sensing and fleet claims tied to behavior and evidence.
