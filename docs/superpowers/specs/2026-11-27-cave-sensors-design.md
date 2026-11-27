# Cave sensing and task co-design

The user explicitly expanded `master_goal.md` beyond racing and delegated
implementation choices for an autonomous overnight run. Build a working
simulation suite with breadth (navigation, vertical passage, search/return) and
depth (hardware, sensors, compute, mapping and behavior). No physical validation
or real sensor accuracy is claimed.

## Approach chosen by the implementer

A fully photorealistic learned perception stack would spend the available effort
on training infrastructure and make controlled hardware comparisons difficult.
A privileged full-map planner would miss the requested sensing dependency. Use
explicit raycast range measurements, thermal line-of-sight detections, occupancy
mapping and online planning in an unknown procedural 3D cave. Use a fast bounded
acceleration flight model for catalog experiments, then independently test saved
waypoints with the existing MuJoCo rigid-body controller. Label these fidelities
separately. No teleportation is called a physics flight.

Catalog dimensions: compatible motor/prop pair, battery, frame, sensor bundle,
compute. Preserve the original three-gene outer contract by representing each
frame + sensor + compute assembly as a composite frame choice with a reversible
ID; an adapter resolves additive sensor/compute mass, power, inertia and cost.
Do not change racing artifacts. The same exhaustive/random/evolutionary search,
budget and raw failure protocols apply. Each candidate gets the same behavior
portfolio (cruise speed, clearance and scan strategy), with separately billed
rollouts and deterministic seed identity.

## Observation boundary and models

Truth occupancy is accessible only to ray acquisition and collision scoring.
Planner consumes measured occupancy, a mission waypoint (navigation tasks), or
frontiers and detected warm targets (search). Thermal measures detection/bearing,
not range; metric localization of a detection requires measured range or a
subsequent approach. The active-IR depth model must not fail simply because
ambient illumination is low. Visible target recognition depends on illumination;
thermal target contrast and range are explicit assumed models.

2D mapping has an explicit vertical-extrusion assumption and can miss overhangs;
3D sensing observes sampled elevation rays. Range noise, reflectance dropout,
scan/update latency, compute throughput, sensor/compute electrical draw and
payload mass all affect results. Localization is a declared dead-reckoning
surrogate, not implemented visual/lidar SLAM or a trained onboard policy.

## Evidence and acceptance

Tests pin occlusion, no-return behavior, darkness/depth distinction, no privileged
map access, sensor mass/power accounting, finite budgets, reproducible artifacts
and native finalist physics. Run controlled layout/light/budget matrices,
independent layout/noise seeds, sensor/compute ablations, equal-cap search
comparisons and a fixed-hardware baseline. Preserve failures and unknowns.
Export standalone scientific figures, BOMs, raw trials, source/provenance and
an inspectable trajectory/map replay. Show where no catalog design succeeds
under the tested bounded protocol without asserting physical impossibility.

Future: calibrated material/photometric models, real scan matching/SLAM,
hardware-conditioned learned control, thermal false-positive datasets and
coupled multi-drone transport. These must not be implied by the overnight demo.
