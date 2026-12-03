# Native cave co-design implementation plan

**Goal.** Fly and rank catalog designs in a native MuJoCo cave with live observations and no preloaded map, following master_goal.md's evaluator boundary.

- Add a seeded cave with branching oblique tunnels, an occluded marker and a lower chamber. Keep simulator truth confined to collision, sensor generation and scoring.
- Add native range measurements, a velocity odometry and attitude surrogate, delayed processing and measured-map clearance. Sample real-valued exploration endpoints and use the existing C2 smoother. Plan new legs during the mission and record actual command and pose traces.
- Search the complete catalog with equal behavior and scenario budgets. Compare cost envelopes and a frozen fixed design. Run reserved layouts and render a representative native flight with FPV and range returns.
- Document measured findings, limitations, how to reproduce the study, and proposed shared-load and scout comparisons. Update the meeting brief, results guide and presentation notes after the flight evidence is ready.
