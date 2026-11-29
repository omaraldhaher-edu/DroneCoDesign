# Smooth cave flight paths

Follow `master_goal.md`: improve the inner flight behavior without changing the
outer hardware contract or silently rewriting earlier results. The user asked
to pull changes first and fix the poor drone path. The clean feature branch was
fast-forwarded to Isk's `feed72e` reliability study before implementation.

## Diagnosis and chosen approach

The saved cave routes are grid-aligned. Native replay additionally imposes zero
velocity and acceleration at every waypoint and a 1.2 s minimum per segment.
The nine routes have 15–47 points; dark search includes 4–14 moves below 10 cm.
The commanded reference spends 28–35% of dark-search time below 0.1 m/s.

Replanning the completed search against the full truth map would change the
information available to the mission. Instead, preserve route order, inspection
positions and substantial direction reversals; remove redundant points only
within a small tolerance and a certified measured-free corridor. Build C2 quintic
Bezier segments with shared nonzero waypoint velocities and zero endpoint
accelerations. Keep explicit stops at the start, finish and inspection/turnaround
anchors. Slow down globally as needed to satisfy certified speed/acceleration
bounds. Reduce local corner velocities when measured clearance cannot certify
a proposed curve; retain the original straight segment as the conservative
geometry fallback. Unknown voxels never certify a new deviation.

Native smooth replay is a separately versioned route-execution fidelity. It
does not retrospectively improve the archived sensor-planner task scores or
claim that sensing closes the native loop. Preserve legacy replay explicitly.
No shortcuts across exploration branches or changes to confirmation/collision
criteria. Default native speed/acceleration limits: 0.9 m/s and 1.2 m/s².

## Evidence

Pin the same nine source artifact hashes. Compare route geometry, waypoint count,
near-stationary time, native completion time, estimated energy, tracking and
contacts with their archived legacy executions. Reproduce a legacy control.
Render a new dark-search and vertical-cave video from actual native simulation.
Record failures as outcomes. Test C2 joins, through-velocities, true stops,
continuous clearance including thin obstacles/unknown space and derivative bounds.
Run the complete regression suite and reconcile the evidence inventory with the
newly pulled reliability data. Existing raw studies stay unchanged.

The user previously delegated routine implementation choices and authorized
feature-branch pushes. Work inline in the existing IDE checkout; no design
approval pause or additional worktree is needed for this repair.
