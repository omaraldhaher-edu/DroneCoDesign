# Hardware-specific controller and trajectory optimization

The simulation-only project now has two independently versioned inner backends:
the historical fixed-gain pace grid (`alan-mujoco-4.0.0-v3`) and joint tuning
(`alan-mujoco-4.0.0-joint-v1`). Old v2/v3 replay files remain supported.

The racing CLI now supports both outer methods with the same joint inner budget
for every admitted design and its separately billed fixed-hardware baseline:

```sh
python -m task2drone.race --catalog bench --method exhaustive --inner-mode joint \
  --inner-rollouts 32 --max-evaluations 27 --output runs/joint_exhaustive
python -m task2drone.race --catalog bench --method evolutionary --inner-mode joint \
  --inner-rollouts 32 --max-evaluations 12 --optimizer-seed 7 --output runs/joint_evolutionary
python .venv/bin/mjpython -m task2drone.replay runs/joint_evolutionary/best_flight.json
```

`--inner-mode fixed` retains the historical default. Joint CLI bounds default to
3–16 s; `--min-lap-time-s`, `--max-lap-time-s` and `--inner-optimizer-seed` expose
the pinned search settings. The old nine-second fixed-reference arm remains a
separate historical comparison, with its own backend and rollout count.

## What is tuned

For every vehicle/mission, the joint backend searches:

- Position-loop natural frequency and damping, mapped to `kp = frequency²` and
  `kd = 2 × damping × frequency`.
- Attitude feedback gain.
- Reference lap duration, continuously rather than only at a fixed grid.
- Smooth gate-aware speed modulation.
- Bounded radial path contraction/expansion between gates.

Mass and full aggregate inertia remain in the controller's force/torque mapping.
The new controller adds a bounded finite-difference estimate of desired attitude
rate, transformed to the actual body frame. Rate feedforward is capped at 8 rad/s
and total commanded body rate at 12 rad/s. It is not the full ideal geometric
controller with angular-acceleration feedforward. The frame convention follows
the geometric desired-rate tracking idea in
[Lee, Leok and McClamroch](https://mathweb.ucsd.edu/~mleok/pdf/LeLeMc2010_quadrotor.pdf).

For base path `p(phi)`, the horizontal coordinates are scaled by:

```text
s(phi) = 1 - c × (1 + cos(6 phi)) / 2
```

At every gate phase `(k+0.5) × 2π/6`, `s=1` and `ds/dphi=0`, so gate centers
and tangents remain unchanged. Contraction `c` lies in [-0.08, 0.12]. Timing
uses `psi = phi + a sin(6 phi)/6`, with slowdown parameter `a` in [0, 0.65]. Its
derivative stays positive; each gate's reference phase remains fixed while speed
can decrease near crossings and increase between them. Position, velocity and
acceleration use analytic derivatives verified against finite differences.

This is joint optimization within a specified smooth trajectory/controller
family. It does not solve unrestricted free-space routing or establish a global
continuous optimum. Mission `path_length_m` describes the nominal environment;
the shaped reference can have a different traveled length. Scoring measures
actual ordered gate-lap time and electrical energy.

## Search and fairness

Default budget: **32 attempted rollouts per hardware evaluation**, with an
independent fresh controller/model each time. Initial anchors retain the original
6/8/10/12/14/16-second fixed-gain behaviors within the requested time bounds.
Additional feedforward-controller starts precede bounded coordinate pattern
search, with seeded restarts for duplicate proposals. Successful candidates rank
by the named time/energy objective; failures use ordered gate progress and
tracking error. No monotonic feasibility-in-speed assumption is made.

Every hardware candidate receives the same search algorithm, bounds, seed and
cap. The fixed-hardware baseline is the 1900KV/DAL 5046 pair, 1300 mAh pack and
105 mm arm frame. Its *own full-cap evaluation* from the exhaustive catalog is
used directly for comparison; it receives no transferred gains and needs no
duplicate simulation. It was chosen to fit the narrowest nonempty opening and
the 0.8 kg payload case under the common limits.

Native solver exceptions, nonfinite state and wall-time expiry remain unknown
evaluation outcomes and cannot prove an empty feasible region. A completed
bounded search that finds no successful plan establishes only no success under
that evaluated protocol. Hardware enumeration proofs are correspondingly scoped
to outputs of this inner algorithm.

The flat request contract represents numeric settings as floats. Integer-valued
budgets/seeds are restored explicitly, fractional values are rejected, and seeds
are restricted to `[0, 2**53)` to avoid floating-point cache-identity collisions.

## Reproducibility and diagnostics

Each result records every proposed plan, outcome, tracking RMS/max error,
actuator-saturation fraction, incumbent objective, exact selected plan and full
selected flight. The request identity includes backend, settings and seed.
Replays use the saved plan without repeating optimization, verify its membership
in the evaluated trace, and reproduce the selected outcome before export.

```sh
python -m task2drone.payload_gap --inner-mode joint --inner-rollouts 32 \
  --workers 3 --plots --output runs/my_joint_sweep

# Larger-budget sensitivity on a small mission subset.
python -m task2drone.payload_gap --inner-mode joint --inner-rollouts 96 \
  --payloads-kg 0.3 --gaps-m 0.43 --workers 3 --plots \
  --output runs/my_refined_joint_cell

# Audit and export portable, compressed raw data plus reproduced winners.
python -m task2drone.evidence runs/my_joint_sweep results/my_joint_evidence \
  --previous runs/payload_gap_v1
python -m task2drone.evidence results/my_joint_evidence --verify
```

Legacy-versus-joint figures compare six fixed-gain pace trials with 32 joint
proposals; their compute budgets differ. Larger-cap finalist checks and
same-budget behavior ablations are needed before attributing improvements to a
particular controller/trajectory ingredient. All energy/dynamics results retain
the explicitly stated simulation assumptions in `hardware_catalog.md`.
