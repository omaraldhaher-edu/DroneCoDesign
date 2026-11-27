# Outer/inner simulator contract v1.0

This is the chosen outer-optimizer integration seam. The inner simulator can
accommodate it through an adapter; porting details do not block outer development.
All fixture values and mock performance are **synthetic illustrative data**.
Python 3.11+ and the standard library suffice for runtime optimization. See
[outer_optimizer.md](outer_optimizer.md) for exhaustive/random/evolutionary search.

## Ownership and replacement

1. The outer caller chooses `CandidateDesign`: immutable string IDs
   `propulsion_pair_id`, `battery_id`, and `frame_id`.
2. `build_vehicle(candidate, mission, catalog)` resolves IDs and assembles a
   `ResolvedVehicle`. It rejects unknown IDs, incompatible nominal voltage, and
   overlapping propellers before an evaluator is called. These raise `BuildError`
   (a `ValueError`) with codes `UNKNOWN_COMPONENT`, `INCOMPATIBLE_VOLTAGE`, or
   `PROPELLER_CLEARANCE`. Invalid types/nonphysical parameters raise `ValueError`.
3. The caller constructs `EvaluationRequest(vehicle, mission, ...)`. The vehicle
   includes candidate IDs in `components`; there is no duplicate candidate field
   that could disagree. Rebuild the vehicle when mission payload changes.
4. The caller depends only on `TaskEvaluator.evaluate(request) -> EvaluationResult`.
   `EvaluationService` performs cheap mission-dependent static screening before
   calling any backend. The mock retains those checks for direct standalone use.
   Adapters add simulator-specific mission checks behind the protocol.

An inner-loop teammate can implement `RealSimulatorAdapter.evaluate` and pass an
instance to the caller instead of `MockTaskEvaluator`. No inheritance is required.
Simulator imports belong in that adapter, outside the hardware/core modules.
The protocol is runtime-checkable for structural conformance; the type annotations
document the signature, and models validate the data. The replacement test uses
the same demo caller with an injected stand-in adapter.

## Fields and conventions

All numbers must be finite. Booleans are not accepted as numeric values. IDs and
other string fields must be nonblank. Unknown JSON keys and unsupported schema
versions are rejected. Constructors supply defaults; serialized requests/results
and provenance must explicitly include `schema_version: "1.0"`. Missing required
fields are errors. `to_json()` / `from_json()` handle nested objects and restore
the inertia tuple from a JSON array. Records are frozen; dictionaries inside
them are not deeply immutable and must be treated as snapshots. Serialization
and mock evaluation revalidate them.

| Model / fields | Meaning and units |
| --- | --- |
| `CandidateDesign` | Three catalog string IDs; no array indices or independent motor/prop choices. |
| `MissionSpec.task_id`, `environment_id` | Task and environment identifiers. The mock supports `racing`; the contract accepts other nonblank IDs. |
| `path_length_m`, `payload_mass_kg` | Positive course length in m, nonnegative passive payload in kg. |
| `max_cost_usd`, `max_mass_kg`, `max_time_s` | Positive budget, takeoff mass, and mission time limits. |
| `min_thrust_to_weight` | Dimensionless required total thrust / weight, at least 1. |
| `energy_reserve_fraction` | Battery energy fraction withheld, in [0, 1). |
| `ResolvedVehicle.components` | Selected `CandidateDesign`. |
| `total_mass_kg`, `payload_mass_kg` | Total takeoff mass including payload; included payload separately recorded. |
| `inertia_diagonal_kg_m2` | Positive `(Ixx, Iyy, Izz)` about body COM, kg·m², with triangle inequalities enforced. Body x forward, y right, z down; off-diagonal terms assumed zero. |
| `total_max_thrust_n` | Sum for all four identical propulsion units, N. Per-rotor limit is this value / 4. |
| `battery_energy_wh` | Nominal battery energy in Wh; usable energy applies mission reserve. |
| `nominal_voltage_v`, `battery_max_current_a` | Nominal V and maximum A; their product is the toy supply limit in W. |
| `propulsion_max_power_w` | Combined four-unit electrical power limit in W, excluding avionics. |
| `arm_length_m`, `propeller_diameter_m` | COM-to-rotor distance and rotor disk diameter, m. Neighbor spacing in X is sqrt(2) × arm length. |
| `avionics_mass_kg`, `avionics_power_w` | Fixed compute/sensors, included in total mass and electrical demand. |
| `cost_breakdown_usd` | Nonempty map of nonnegative USD costs. `cost_usd` property sums it. |
| `topology`, `rotor_count`, `model_version` | Fixed `quad_x`, integer 4, and vehicle model/fixture version. |
| `EvaluationRequest.vehicle`, `mission` | Complete resolved physics and mission, including all mock constraints. |
| `seed`, `backend`, `fidelity` | Nonnegative integer seed, versioned backend tag, and fidelity tag. Mock accepts `mock-v1` and `synthetic`. |
| `inner_loop_settings` | Flat map of named finite numbers, strings or booleans. Mock accepts only optional numeric `speed_scale` in (0, 1], default 1. Unsupported settings raise `ValueError`; none are silently ignored. |
| `EvaluationResult.status` | `ok`, `infeasible`, `timeout`, or `failed`; see semantics below. |
| `metrics` | `time_s`, `energy_wh`, `mass_kg`, `cost_usd`, boolean `success`. Time/energy can be null when not evaluated; no magic penalty. |
| `constraint_violations` | Named signed residuals; **g(x) <= 0 is feasible**. Contains satisfied checks as well as violated ones. A missing key means that check was not performed. |
| `failure_code`, `failure_message` | Null on success; nonblank machine code and readable explanation on every unsuccessful outcome. |
| `provenance` | SHA-256 candidate/request IDs, task/environment IDs, seed, backend, fidelity, vehicle model version, inner settings, schema version. |
| `diagnostics`, `artifacts` | String-to-string maps, default empty. Artifact values may later be agreed paths/URIs; the mock creates none. |

Request hashes normalize float fields (so `1000` and `1000.0` agree), then use
sorted, indented JSON from `to_json()`, including vehicle,
mission, seed, settings, backend/fidelity and schema version. They are audit IDs,
not a caching implementation or a cross-language canonical JSON standard. Store
the request with its result to reproduce it. No runtime or timestamp is inserted
in mock results, so complete results are deterministic; the seed is retained but
unused by the toy equations. `environment_id` identifies the course but adds no
weather, geometry, or sensing effects beyond explicit mission inputs.

## Assembly assumptions

The fixture has two propulsion pairs, two batteries, and two frames. Each pair's
mass, cost, thrust and power describe **one motor + compatible propeller + ESC**;
the builder multiplies them by four. Not every Cartesian combination is valid:
`pair_eco` cannot use `battery_6s` because of voltage. This is not an exhaustive
catalog or compatibility database.

The fixed avionics bundle is 0.12 kg, 8 W, and $40. Passive payload adds mass,
with zero incremental cost and power. All components are symmetrically mounted;
COM is the body origin. Propulsion units are point masses at the rotor centers.
For unit mass u, arm length L, and remaining central mass c, toy inertia is
`Ixx = Iyy = 2*u*L² + c*0.04²` and `Izz = 4*u*L² + c*0.04²`.
This is an assembly placeholder, not an aerodynamic or structural model.

## Mock equations, constraints, and status

Let M be total mass (kg), T total maximum thrust (N), L arm length (m),
s the speed scale, and D path length (m). Toy coefficients carry the implicit
units needed by these expressions; they have not been calibrated:

```text
twr = T / (M * 9.80665)
speed_m_s = s * (8 + 2 * (twr - 1)) / (1 + 2 * L)
time_s = D / speed_m_s
power_w = avionics_power_w + 100 * M + 0.8 * speed_m_s²
energy_wh = power_w * time_s / 3600
```

Propulsion changes thrust and mass, battery changes mass/energy/supply, and frame
changes mass and arm length; each choice affects the measured toy metrics.

| Residual key | g(x), with units indicated by suffix |
| --- | --- |
| `static.cost_usd` | vehicle cost − maximum cost |
| `static.mass_kg` | takeoff mass − maximum mass |
| `static.thrust_to_weight` | minimum required thrust/weight − actual thrust/weight (dimensionless) |
| `static.supply_power_w` | propulsion power limit + avionics draw − battery voltage × current limit |
| `mission.energy_wh` | toy mission energy − battery energy × (1 − reserve fraction) |
| `mission.time_s` | toy mission time − maximum time |
| `mission.power_w` | toy demand − min(propulsion limit + avionics draw, battery supply limit) |

- `infeasible`: a static check is positive; no mission is evaluated. Code
  `STATIC_CONSTRAINT_VIOLATION`, `success=false`, time/energy null, all static
  residuals included. The supply check conservatively requires the battery to
  support simultaneous peak propulsion plus avionics; there is no power derating.
- `ok`: the evaluator completed the toy calculation. Mission checks can still
  be positive: then `success=false`, code `MISSION_CONSTRAINT_VIOLATION`, and
  computed time/energy remain available. In an energy failure, these are modeled
  full-course requirements, not observations of an actual completed flight.
- `timeout`: reserved for an adapter's recognized solver deadline expiration.
- `failed`: reserved for recognized backend execution failures. Adapters should
  translate known failures with diagnostic details, not blanket-catch programming
  errors. The mock does not fabricate timeouts or execution failures.

Successful missions require `status=ok`, non-null time/energy, no positive
residuals, and null failure fields. Infeasible results require a positive
residual. Every unsuccessful outcome requires a code and message. A real crash
may have `ok`/`success=false` with a task failure code even if no numeric residual
captures it; status records evaluator execution, not flight completion.

## Sample JSON request and result

The checked-in [request](examples/request.json) and [result](examples/result.json)
are complete JSON objects from the feasible demo, including schema versions and
provenance. Load them with `EvaluationRequest.from_json(...)` and
`EvaluationResult.from_json(...)`. `python -m task2drone.demo` emits both full
examples (request and result for each case) and exercises JSON round trips.

Selected feasible result fields (rounded here for readability):

```json
{
  "status": "ok",
  "metrics": {
    "time_s": 134.056044,
    "energy_wh": 5.530412,
    "mass_kg": 0.96,
    "cost_usd": 295.0,
    "success": true
  },
  "failure_code": null,
  "failure_message": null
}
```

With `max_cost_usd=200`, selected fields become:

```json
{
  "status": "infeasible",
  "metrics": {
    "time_s": null,
    "energy_wh": null,
    "mass_kg": 0.96,
    "cost_usd": 295.0,
    "success": false
  },
  "failure_code": "STATIC_CONSTRAINT_VIOLATION",
  "failure_message": "Static limits exceeded: static.cost_usd",
  "constraint_violations": {"static.cost_usd": 95.0}
}
```

These two excerpts omit provenance and other residuals; use the complete example
files or demo output for deserialization.

## Adapter integration checklist (does not block the outer optimizer)

The working defaults above define the current API. Resolve the following while
porting the inner simulator, extending the schema/version when necessary:

1. Does the real model need a full 3×3 inertia tensor, explicit COM/rotor
   positions, rotation directions, or different body/world axis conventions?
2. Which thrust/torque/power curves, voltage-dependent limits, and motor dynamics
   does it consume? How should battery sag, discharge and power limits be modeled?
3. Are resolved physical parameters sufficient, or does the adapter need catalog
   IDs, CAD/model assets, and a simulator-specific vehicle identifier as well?
4. How are course geometry/environment assets referenced? What precisely defines
   lap time, success, safety, energy consumption, and the inner-loop objective?
5. Which solver/controller settings and objective weights must be versioned?
   The current flat settings map is provisional; nested settings need an agreed
   schema change. No objective weights or solver-specific parameters are invented.
6. Is the simulator stochastic? Which random seeds and repetitions are needed,
   and what execution/runtime metadata must accompany real results?
7. What timeout/cancellation interface, partial metrics, and stable backend or
   task failure codes should the adapter expose? Who owns each feasibility check?
8. Should artifacts be local paths, relative paths, or URIs? Who owns their
   lifetime, access, and portability across machines?

The outer core now provides screening, request-identity caching, repeated-seed
evaluation, and trial logging around this interface. Adapters must return matching
provenance (use `task2drone.provenance.provenance(request)`) and the requested mass
and cost. CLI adapters load from `--evaluator module:factory`; version their behavior
with `--backend` and `--fidelity`. No exception handler in the optimization core
silently converts programming errors into poor fitness.

## Implemented MuJoCo adapter

`task2drone.adapters.mujoco:MujocoTaskEvaluator` now implements this contract.
It consumes resolved physics plus component IDs, inserts exact aggregate mass
and diagonal inertia into Alan's MJCF, and uses the `alan_figure8_v1` mission.
It measures an ordered gate-0-to-gate-0 lap with gate collisions enabled. One
hardware evaluation tests a common finite grid of reference paces with fixed
controller gains and reports the best successful measured lap. Seeds are
deterministic metadata until disturbances/randomization are introduced.

For this backend, metric `time_s` and `energy_wh` refer to the measured lap;
battery feasibility uses full-flight estimated energy including takeoff. Power
is explicitly an uncalibrated actuator-load estimate, not measured battery
physics. A saved successful flight is reproduced before its exact request and
trajectory are exported for replay. See [mujoco_integration.md](mujoco_integration.md)
for flags, versions, assumptions and executed comparison results.

The v3 adapter also supports the versioned open/technical/restricted profiles in
`task2drone/tracks.py` and centered payloads. Reference, physical gates, scoring
and replay consume the same profile. A content-hashed
`manufacturer-static-v1:<hash>` vehicle model selects the pinned EMAX static
power profile; its voltage and peak thrust/power must agree with the resolved
vehicle. Unknown/mislabeled profiles reject before physics. The wire schema is
unchanged; explicit curve fields are a future contract revision for portability.
See [hardware_catalog.md](hardware_catalog.md) for the registry, source manifest,
nominal-voltage approximation and current-limit assumptions. Version-2 original
synthetic replay artifacts remain supported.
