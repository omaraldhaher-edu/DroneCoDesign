# Next development and research gates

The current suite is simulation-only and supports a presentation in a week. It
is not the final platform. `master_goal.md` remains the architectural reference.

## First: optimize reliable hardware, not only nominal speed

The strongest current finding is that nominal lap gains can disappear under
physical uncertainty, while independently trained retiming substantially improves
completion. Next, put the uncertainty distribution **inside** the inner objective
for every hardware candidate, with the same training scenarios and rollout cap.
Rank task completion and safety before speed; freeze finalists before unseen
conditions. Report success/time/energy jointly and include fixed hardware with
the identical robust training. This closes a gap the current four-design
retiming study deliberately leaves open.

The [single-cell hardware selection study](reliable_hardware_experiments.md)
now compares all 20 eligible designs at 0.3 kg / 0.50 m with equal pace training.
Thirteen tied on training completions, and the retimed nominal winner finished
38 of 40 fresh trials. Other cells and disturbance-aware path and gain tuning
remain open.

Extend convergence checks to the largest nominal hardware-benefit cells and
compare controller-only, timing-only, path-only and full tuning with equal total
compute. Consider adaptive allocation only with a separate fixed-cap comparison.
Preserve near ties instead of presenting every selected BOM as a meaningful
hardware distinction. Validate sensitivity to power maps, battery voltage,
actuator/drag/inertia assumptions and integrator period without calling it
physical calibration.

## Then: deepen the cave observation boundary

The cave suite implements raycast ranging, occupancy evidence, frontier/A*
planning and bearing triangulation under sensor, compute, mass and power budgets.
Its thermal detector and localization remain surrogates. Replace idealized
recognition with actual rendered images/depth scans and a declared processing
pipeline; implement scan matching or visual/inertial estimation with measured
drift, latency and failure states. Evaluate texture, reflectance, occlusion and
thermal contrast separately from ambient brightness. Active depth must not be
assumed to fail just because the lights are off.

Add wider procedural families, caves unseen during design, partial collapses,
moving obstacles and stronger return/exploration requirements. The 0.35 m voxel
planner can reject a physically passable sub-voxel centerline; compare a finer or
continuous local planner. Search real sensor mount orientations with rigid
extrinsics and installation geometry, and validate their coverage. Increase the
sampling density to show that selected sensor rankings do not hinge on a small
subsample. Give sensing modalities and odometry separate random streams, and
verify unused sensors cannot change another modality's measurements except
through declared physical effects. Treat fast-model ranking and native state-feedback route verification
as separate evidence until sensing actually closes the native control loop.

## A useful configuration tool before a full editor

The portable cave evidence inspector is a read-only first step. Build a thin
task/environment configuration tool around versioned, validated schemas, with
units, observation/action contracts, geometry previews and explicit budget/
fidelity choices. Add progress/cancel/resume, immutable experiment IDs, complete
failure logs and replay downloads. A full 3D editor is worthwhile after the
mission contracts stabilize. Keep simulator implementation details out of normal
task configuration screens.

## Sensor-only learning

Establish an estimator/controller baseline before training. Define exactly what
the actor can observe at runtime and whether teachers or critics can see
privileged state during training. Compare a fixed-vehicle policy, a hardware-
conditioned policy and per-hardware adaptation with equal training compute and
unseen hardware/environment tests. The current hand-written, state-feedback
racing controller and native cave verification do not establish onboard learning.

## Cooperative transport and role specialization

Start with actual coupled object/attachment/cable dynamics, two drones, load
sharing, self/team collisions and a full-state controller baseline. Then add a
fleet design contract with individual hardware, shared payload and fleet cost/
energy constraints. Verify force balance and payload motion before optimization.

For a scout to emerge, give the team useful hidden information, meaningful
communication delay/cost and a shared mission objective. Compare homogeneous,
assigned-role and full-map teams; remove sensing/communication to test the value
of specialization. If both drones must continuously supply lift to a heavy
object, one cannot abandon the load to scout: use a scouting phase before lift,
a support mechanism, or a third drone. Distinct hardware choices alone are not
evidence of an emergent role.
