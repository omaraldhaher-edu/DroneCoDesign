# Frozen-plan racing validation

Six plans from the nominal racing studies were replayed in MuJoCo 4.0.0 with
their original hardware, path, timing and control gains. The 0.3 kg / 0.50 m
and 0.6 kg / 0.70 m cells compare the nominal catalog winner with the fixed
vehicle, each selected with the same 32-proposal per-vehicle tuning budget.
The 0.8 kg / 0.35 m cell selected the fixed vehicle in the catalog search.
Its two rows compare the 32- and 96-proposal plans on that same vehicle to
probe the effect of nominal tuning depth.

## Scenario design

Every plan sees the same 20 held-out draws from independent uniform
distributions, generated with seed 20261127. These are stipulated
engineering perturbations for this simulation study. Hardware variation
and environmental probabilities have no measured calibration.

| Actual plant quantity | IID range |
|---|---|
| Aggregate mass and principal inertia | 0.95–1.05 × nominal, scaled together |
| Motor force and reaction torque at the same command | 0.90–1.05 × nominal |
| First-order motor lag time constant | 0.80–1.25 × nominal 30 ms |
| Fluid density and viscosity | 0.70–1.30 × nominal |
| Constant world-frame horizontal airflow | Each component independently uniform from −2 to +2 m/s |
| Physics and controller update period | 2 ms in every draw |

Only the plant sees the mass, inertia, thrust, lag and fluid changes. The
controller keeps its nominal mass, inertia, mixer and command limits. A
separate timestep check updates the controller's known sample period for its
finite-difference feedforward. Wind acts through MuJoCo's simple body fluid
model. The simulated airframe geometry and mission clearance are fixed.
The nominal catalog/current/mass screens describe the submitted vehicle;
these runs score actual lap completion and estimated energy reserve.
Thrust derating models reduced force at the same nominal-equivalent motor
effort, so estimated power still uses the nominal static bench curve at
that effort. Battery voltage dynamics, wind turbulence, propeller inflow
and power-map error remain out of scope.

Each plan also gets one unchanged nominal run and nine deterministic checks
including a 1 ms and 0.5 ms timestep, +8% mass/inertia, −15% thrust, +50% lag,
+50% drag, two 4 m/s winds along different world axes and a combined case.
Those nine cases are individual probes. Completion intervals use only the
20 IID draws. Wilson intervals describe finite-draw uncertainty conditional
on the assumed distribution and this fixed plan. Native numerical failures
and wall timeouts produce unknown outcomes. If a plan has any unknowns, the
report gives the range of possible observed completion fractions and omits
an interval. Pairwise time and energy comparisons include only the scenarios
where both plans completed the ordered lap.

## Frozen-plan results

All six nominal flights reproduced the archived lap time and estimated lap
energy. There were 180 scored race flights and no unknown simulator outcomes.

| Payload / opening | Frozen plan | Nominal time | Held-out laps | 95% Wilson interval |
|---|---|---:|---:|---:|
| 0.3 kg / 0.50 m | Co-design | 4.066 s | 3/20 | 5–36% |
| 0.3 kg / 0.50 m | Fixed hardware | 5.754 s | 5/20 | 11–47% |
| 0.6 kg / 0.70 m | Co-design | 4.085 s | 7/20 | 18–57% |
| 0.6 kg / 0.70 m | Fixed hardware | 4.577 s | 10/20 | 30–70% |
| 0.8 kg / 0.35 m | Same hardware, 32 proposals | 9.343 s | 0/20 | 0–16% |
| 0.8 kg / 0.35 m | Same hardware, 96 proposals | 7.651 s | 3/20 | 5–36% |

![Frozen racing plans under held-out plant perturbations](../results/validation_v1/robustness.png)

For the two hardware comparisons, every co-design finish was also a fixed
hardware finish. Across those shared successes, the co-design median paired
time advantage was 1.686 s (3 scenarios) and 0.480 s (7 scenarios), at median
estimated lap energy increases of 0.623 Wh and 0.204 Wh respectively. The
fixed vehicle completed two and three additional scenarios. The completion
intervals overlap, and paired time and energy describe the completed subset.
The heavy narrow-gap refinement improved nominal time and completed three
draws, while the 32-proposal plan completed zero. The sample contains zero
paired finishes for a disturbed time/energy comparison of those two plans.

The 0.3 kg / 0.50 m nominal winner collided at both finer update periods,
indicating sensitivity to integration and controller discretization. The
other five plans completed at both 1 and 0.5 ms. Their lap time shifts were
at most 7.2 ms compared with 2 ms. All six plans failed the individual +8%
mass, −15% thrust and +50% lag cases, as well as the combined case. Failures
in these scenarios were contact with course geometry or an invalid order of
gate crossings. The nominal search optimized lap time and chose plans with
little margin under these modeled changes. The measured completion rates
apply to the exact hardware, controller and environment combinations in the
archive and to the stated perturbation model.

## Robust retiming

A separate study keeps the four hardware and gain combinations from the two
equal-budget comparisons. Its only trained parameter is the reference lap
duration. Each original duration is multiplied by 1.0, 1.2, 1.5 or 2.0, capped
at 25 s. The four variants see the same eight training scenarios from seeds
1001–1008, so each hardware and gain combination receives 32 extra simulated
training flights. Completion count ranks first. Among variants completing all
eight, mean training lap time breaks ties. Remaining ties use the smaller
declared multiplier. Zero completed training laps leave no selection, and a
numerical or runtime failure leaves the training selection unknown.

The selected durations are frozen before testing on seeds 2001–2020. Each
original plan also runs on those same test scenarios as a paired control. The
nominal case is rerun separately. Both splits use the perturbation ranges listed
above. The results apply to these four fixed hardware and gain combinations
under the assumed uncertainty distribution. A catalog-wide search over reliable
hardware, gains and trajectories would require a separate tuning budget.

The study ran 128 training flights and 168 test flights, including the eight
nominal test controls. There were zero unknown simulator outcomes. Every
original finish also completed at the trained pace.

| Payload / opening | Hardware | Selected pace multiplier | Original → trained completions | Trained 95% Wilson interval |
|---|---|---:|---:|---:|
| 0.3 kg / 0.50 m | Co-design | 2.0× | 3/20 → 16/20 | 58–92% |
| 0.3 kg / 0.50 m | Fixed | 1.2× | 3/20 → 12/20 | 39–78% |
| 0.6 kg / 0.70 m | Co-design | 1.5× | 4/20 → 18/20 | 70–97% |
| 0.6 kg / 0.70 m | Fixed | 1.5× | 7/20 → 20/20 | 84–100% |

![Completion and lap time before and after training the pace](../results/validation_v1/retiming_v1/retiming.png)

Among the scenarios where both paces completed the lap, the trained pace
took 1.15–3.96 s longer and used 0.14–0.83 Wh less estimated lap energy, using
the median paired difference within each of the four designs. After both
vehicles receive the same pace search, the co-design vehicle has more
completions and longer completed laps at 0.3 kg / 0.50 m. At 0.6 kg /
0.70 m, the fixed vehicle has more completions and the co-design vehicle
has shorter completed laps. The test set supports a pace–completion
trade-off in this simulator. Holdout scores were never used to choose a pace.

## Reproduction

```sh
python -m task2drone.validation --source results --output results/validation_v1
python -m task2drone.validation --output results/validation_v1 --verify
python -m task2drone.validation --retime
python -m task2drone.validation --retime --verify
python -m pytest -q tests/test_validation.py tests/test_bench.py tests/test_mujoco_adapter.py
```

The [archive](../results/validation_v1) contains all frozen requests and plans,
source checksums, complete generated scenarios, individual outcomes and tracking
metrics, derived statistics, physics checks and software fingerprints.
`--verify` checks checksums, regenerates scenario inputs from the manifest
seed, and recomputes statistics and original nominal time/energy reproduction
from the raw archive. Running without `--verify` reruns the physics. The first
run's whole-repository start and end fingerprints differ because other adapters
were being developed in the workspace during this study. The frozen racing
source remained unchanged while the 180 flights ran.

The [retiming archive](../results/validation_v1/retiming_v1) records the two
scenario splits, each pace variant, scored outcomes for all training and test
flights, and the selection recomputed by its verifier. Its matching execution
fingerprints are from an isolated source snapshot.

The local physics checks verify that the model uses aggregate mass/inertia,
steady actuator effort of `mg/4` gives approximately zero vertical
acceleration at rest, and a 10% wrench reduction at that same effort produces
approximately −0.981 m/s². They also check the initial first-order
lag response, a passive force in the direction of airflow, avionics idle draw,
one-step watt-second integration to Wh and energy-reserve termination. These
are implementation checks for the assumed models. The [static bench
tests](../tests/test_bench.py) also verify curve interpolation and peak power.

## Integrated-pose contact audit

The historical racing scorer reads the contact array left by `mj_step`,
which can describe the state before the latest integration. The supplemental
audit recalculates contacts with `mj_forward` on a scratch copy of each
integrated state before scoring collisions and gate crossings. The scratch
copy preserves the live controller, integration state and solver warm-start.
A one-step regression enters floor contact at 2.002 s. The refreshed contact
array detects the event on that tick, with an identical live integration
state to an ordinary step.

The audit starts from archived successful outcomes. Its source coverage
includes all 16 nominal sweep winners, four 96-proposal refinements, and
every successful flight in the frozen-validation and retiming training/test
logs. It deduplicates by full request, plan, scenario and contact policy.
Each source retains an identity tied to its original outcome, so repeated
references to a nominal replay remain traceable. The archived historical
failures fall outside the audit domain.

The audit linked 253 archived successes to 245 distinct reruns. All 245
completed with the same gate sequences, exactly matching every recorded gate
crossing time, lap time and estimated lap energy. The positive-outcome scope
supports the reported completions. A fresh-contact catalog enumeration would
be a separate experiment. The [audit archive](../results/race_collision_audit_v1)
records raw policies and outcomes, source checksums, the replay-domain hash
and matching runtime source fingerprints.

```sh
python -m task2drone.race_collision_audit --workers 3
python -m task2drone.race_collision_audit --verify
python -m pytest -q tests/test_race_collision_audit.py
```
