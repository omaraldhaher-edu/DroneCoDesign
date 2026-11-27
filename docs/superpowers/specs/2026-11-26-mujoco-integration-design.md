# MuJoCo integration design

Connect the existing outer optimizer to Alan's CPU simulator and replay the best
successful hardware selection. `master_goal.md` remains the project authority.
The user previously delegated routine choices ("assume what is best") and now
explicitly requests implementation, exhaustive/evolutionary runs and replay.

## Approaches and decision

- Adopt Alan's simulator behind `TaskEvaluator`: selected because it preserves
  existing search, budget, logging and catalog APIs and allows both workstreams
  to remain independent.
- Rewrite the search around `DroneDesign`: rejected because it discards the
  catalog/compatible-pair contract and existing experiment infrastructure.
- Wait for RL/real battery models: deferred because neither is necessary for a
  measured gate-racing integration, while their absence must remain explicit.

## Contract

- Four identical propulsion units, one battery and one discrete frame; no new
  hardware search dimensions. Add a small explicitly synthetic flight catalog.
- Translate geometry and total thrust; preserve exact resolved total mass and
  diagonal inertia using an explicit MuJoCo inertial element. Convert FRD to
  MuJoCo's forward/left/up convention (diagonal moments are unchanged).
- Keep the original demo behavior unchanged by default. Add optional XML input
  to `QuadSim`, and package/import the simulator consistently from the repo root.
- One evaluation tries a fixed grid of reference lap times with identical
  controller gains/settings for every hardware design. Choose the fastest
  successful measured lap. Count inner rollouts in diagnostics, separately from
  the existing one-request-per-hardware evaluator-call budget.
- Require ordered gates 0,1,2,3,4,5,0; measure a lap between the two gate-0
  crossings, interpolating crossing time/position in the oriented gate frame.
  Reject missing/out-of-order gates and account for airframe clearance. Enable
  gate collisions for evaluated flights; log collision/timeout/energy failures.
- Electrical energy is an explicitly synthetic actuator-load power estimate;
  it is not validated battery/RPM/voltage physics. Feasibility accounts for full
  flight energy including takeoff; metric time/energy describe the measured lap.
- Store exact requests, selected reference pace, results and a reproducible best
  flight artifact. Replay reconstructs the same hardware/settings/reference,
  using `mjpython` for interactive viewing on macOS, or produces a video.
- Use a dedicated figure-eight mission with actual course length; do not
  silently reinterpret the mock's 1000 m course.

## Scope and completion

Deliver adapter tests and real MuJoCo tests, run exhaustive and evolutionary
searches and a fixed-hardware comparison, save selection/report/replay artifacts,
and update the master task list with proposal-grounded remaining work. Keep
changes local; do not push or commit. Existing uncommitted optimizer files stay
in the current feature checkout so the user can run the integration there.

Real component data/calibration, PPO training, dedicated multiobjective search,
sim-to-real experiments and hardware fabrication remain separate milestones.
