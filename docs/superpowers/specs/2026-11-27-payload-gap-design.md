# Payload/gap maps and research roadmap

Authority: master_goal.md and the user's request to sweep payload/gap, include
empty regions, explain remaining project goals and plan sensing/team extensions.
Routine implementation choices are delegated by the standing instruction. Keep
the current workspace and all changes local/uncommitted; do not push.

Extend the technical figure-eight with a canonical parameterized environment ID
encoding the square gate-2 opening. The path and other five gates stay fixed.
Validate finite positive widths and preserve original profiles/v2 replays. The
ID must reproduce geometry in a fresh process without a mutable registry.

Use full enumeration of the 27-design bench catalog for every payload/gap cell,
at a fixed $300 cost cap and the existing 1.5 kg mass cap. Default payloads:
0/0.3/0.6/0.8/1.0 kg; openings: 0.30/0.35/0.43/0.50/0.70 m. Default pace grid:
6/8/10/12/14/16 s. Record complete requests/results, failure counts, feasible
count, best BOM/time/energy, proof status and actual calls/rollouts. Distinguish
known static-only rejection, no successful tested flight, unknown outcomes, and
successful but unproven incumbents. Empty cells mean no success in this catalog,
controller, pace grid and mission limits; never universal physical impossibility.

Approaches considered: bounded evolutionary-only maps are cheaper but cannot
justify empty regions; larger exhaustive mission/seed matrices are unnecessarily
expensive at this stage. Chosen: exhaustive maps, with the existing evolutionary
optimizer available for separate representative comparisons under explicit caps.
Maps show exact fastest selection and count alternatives within 20 ms, an
engineering performance tolerance, not a confidence interval. Do not overinterpret
millisecond switches as robust hardware changes.

Parallelize independent cells using ordinary local worker processes (not agents),
each with an independent cache/evaluator/output directory. Persist completed cells
incrementally and validate the whole request before work. Export JSON/CSV plus
categorical motor/battery/frame maps, lap-time and feasible-count maps. Mark
unknowns differently from empty cells. Archive inputs/source manifest. Reproduce
representative winners, including a load case near the boundary.

Write a staged roadmap based on unmet master-goal criteria: calibration, stronger
inner solver, robust fair comparisons and real delivery phases; then stable task/
environment/observation contracts and a thin configuration tool; onboard sensing
with sensor-dependent behavior and held-out lighting; cooperative transport and
team hardware/behavior optimization. Planning only for those larger extensions.
Explain that two indispensable carriers cannot simultaneously become one carrier
and an independent scout; propose staged scouting or three vehicles. Role
emergence requires useful hidden information, communication, constraints and
ablations, not a guaranteed GA outcome. Cite primary sources for research context.
