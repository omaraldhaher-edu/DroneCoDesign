# Joint inner optimization and simulation presentation evidence

Authority: master_goal.md and the user's latest request. User authorizes pushing
after the tuned-inner-loop sweep, then continuing the four core priorities until
there is credible presentation evidence. Clarification: **simulation only**, no
physical hardware; presentation in about a week, assume a 10-minute talk, results
remain iterative. Physical flight calibration is not a prerequisite for this scope.

## Checkpoint A: fair joint controller/trajectory optimization

Preserve existing v2/v3 artifacts. Add a separate versioned tuned backend. Its
per-hardware evaluation uses a bounded, reproducible continuous search with an
equal rollout cap for every hardware and fixed-hardware baseline. Search positive
position frequency/damping/attitude gain plus lap duration, gate speed modulation
and a bounded between-gate path contraction. Gate centers and tangents remain
fixed. A new controller adds bounded desired-attitude-rate feedforward to the
existing mass/inertia-aware controller. Retain legacy gain/pace anchors, so the
search can retain an old successful behavior. Record every proposal, failure,
tracking/saturation diagnostic, incumbent and selected complete flight plan.

Options considered: a larger gain/pace grid costs too much and preserves coarse
timing artifacts; a full free-space optimal-control solver is a larger project.
Choose bounded derivative-free joint tuning of a gate-preserving spatial path
and smooth timing profile. This is a local parameterized optimizer, not proof of
global continuous optimality. Use the same algorithm, seed, cap and bounds for
all candidates and fixed hardware. Refine representative finalists at a larger
cap to assess sensitivity. Budget exhaustion is a normal bounded-search outcome;
native numerical failure/timeouts remain unknown evaluation outcomes.

Selected plans must replay independently without rerunning search. Inputs, plan
family/version, optimizer seed, budget and bounds are in request identity; full
selected parameters are in result diagnostics. Keep old request/flight schemas
where possible. Extend the sweep with explicit inner-mode settings and retain
complete/empty/unknown distinctions. Rerun all 25 cells, baseline controls and
representative exhaustive/evolutionary comparisons; report both hardware-call
and actual rollout costs. Review, test, commit and push checkpoint A to the
current branch without rewriting teammate history.

## Checkpoint B: evidence for the four simulation priorities

1. **Physics verification and sensitivity:** check rigid-body aggregate parameters,
   static curves, hover/limits and timestep behavior; vary assumed mass, thrust,
   lag and drag. Distinguish verification from empirical calibration. No claims
   about real endurance, connector limits or sim-to-real validation.
2. **Inner behavior:** representative larger-budget refinements, same-capability
   fixed hardware, trajectory/controller ablations and objective-aware metrics.
3. **Delivery:** add a complete, scored pickup/carry/deliver/return simulation with
   dwell criteria, payload shape/attachment, mass/inertia transitions and reserve.
   Begin with centered rigid payload, explicitly defer cable swing/off-center COM
   if outside the chosen fidelity. Preserve the racing adapter boundary.
4. **Independent validation:** tune nominally, freeze selected hardware/behavior,
   evaluate common reproducible held-out disturbances/model mismatches. Report
   success, failures and uncertainty honestly; do not retune on held-out cases.

Create a compact, reproducible presentation evidence package: saved raw results,
source/config versions, BOMs, comparison/feasibility/convergence/robustness figures,
representative replays/video, 10-minute talk outline and supported claims/limits.
No fabricated measurements, guaranteed hardware advantage or universal optimality.
Update master_goal.md to the clarified simulation-only scope and remaining work.
Further sensing/team/UI ideas stay research roadmap items unless separately asked.
