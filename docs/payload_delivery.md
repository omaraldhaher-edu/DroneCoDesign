# Next application: payload delivery through a narrow passage

Selected by the user on 2026-11-27. This extends the master goal from racing to
task-dependent hardware selection while retaining a fixed four-rotor topology.

## What works now

The simulator accepts a centered passive payload and four versioned figure-eight
profiles. `restricted_figure8_v1` has the same reference path as the technical
course and one **0.43 m square opening**; the other gates remain 1.5 m. Gate
scoring subtracts a conservative radius `arm_length + prop_radius` in both the
horizontal and vertical directions. Static screening requires another 5 mm per
side. This deliberately conservative envelope is not a tilt-aware footprint.
Payload changes mass and approximate inertia. It does not yet have its own
shape, COM offset, aerodynamic drag, attachment, pickup or dropoff.

This is a payload-and-aperture precursor. Calling it a completed delivery task
would require modeling delivery success.

The first independent payload/opening sweep is now implemented and executed:
`python -m task2drone.payload_gap --workers 3 --plots --output runs/my_gap_map`.
It reconstructs parameterized square openings, fully enumerates each cell and
plots selected components, near-ties, feasible counts and no-success regions.
See [payload_gap_experiments.md](payload_gap_experiments.md). Rectangular passages,
payload shape/COM, delivery phases and disturbed validation are still future work.

## Why maximum thrust-to-weight is insufficient

T/W bounds collective acceleration and helps hover/turning feasibility. Lap or
mission time also depends on actuator lag, inertia, drag, tracking error,
clearance and the behavior planner. Larger props can improve static efficiency
but need more space; larger packs add energy and mass; extra thrust may not help
if the controller misses the opening. The current model can expose some of these
tradeoffs, but its fixed gains and coarse pace grid can also create rankings
that change after controller tuning. Report that sensitivity before making
hardware claims.

## Proposed next implementation

1. **Controlled mission sweep.** Independently vary payload 0/0.15/0.30/0.50 kg
   and opening 0.35/0.43/0.55/0.80 m on the same path. Extend the registry with
   content-hashed custom geometry or explicit environment parameters. Keep each
   compared algorithm's pace grid, constraints, model and call cap identical.
   Plot feasible hardware count, best mission time/energy and selected BOM as
   heatmaps. Include impossible cells rather than changing the required payload.
2. **Actual courier mission.** Start → pickup/dwell → passage → delivery/dwell
   → return. Proposed acceptance thresholds: within 0.2 m, speed below 0.2 m/s
   for 2 s at pickup and delivery, all required crossings in order, no contacts,
   reserve energy on return. These numerical thresholds are design proposals.
   Change vehicle mass/COM/inertia after pickup and dropoff; validate each phase.
   Include payload shape and attachment in collision geometry.
3. **Route-versus-hardware choice.** Give a short narrow route and a longer wide
   detour to the same destination. The outer loop selects hardware; the inner
   planner chooses a feasible route and behavior for each candidate. Compare
   identical route/planner capability for fixed hardware and co-design. This is
   where a small drone can beat a more powerful one by using a shorter route.
4. **Endurance and robustness.** Sweep route distance or repeated deliveries so
   the larger pack can earn its mass. Include full-flight energy, takeoff,
   dwell and reserve. Validate finalists with wind, payload COM offset, battery
   mass tolerances, lower voltage and tracking disturbances. Separate optimizer
   seeds from stochastic simulator seeds and held-out scenarios.

## Objectives, evidence and ownership

Hold requested payload and destination fixed. First require successful delivery
and return; then minimize mission time subject to cost, mass, space, current and
energy limits. Preserve energy and cost as separate metrics and report a visited
Pareto set. For energy-focused runs, the inner solver must also select behavior
for energy; the current adapter always chooses the fastest successful pace.
An energy ranking of those fastest-pace hardware results is not joint
minimum-energy optimization.

Outer work: component catalog, build constraints, mission sweeps, failure logs,
fair optimizer comparisons and BOM reports. Inner work: route and phase planner,
payload transitions, controller adaptation and disturbances. Shared work: explicit
curves, current/voltage model, payload geometry/COM and measured calibration.

Success for this extension means task/budget-dependent hardware changes that
survive finer pace grids, controller tuning and held-out conditions, with an
equally capable fixed-hardware baseline. Do not tune costs, physics or payload
requirements merely to force different winners.
