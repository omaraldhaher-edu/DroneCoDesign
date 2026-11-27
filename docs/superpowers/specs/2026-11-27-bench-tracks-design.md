# Manufacturer-data catalog and mission experiments

Authority: `master_goal.md`, particularly milestones 7 and the task/budget-dependent
hardware goal. User requests catalog expansion and both optimizers across budgets
and tracks; selects payload delivery through a narrow passage. Prior instruction
delegates routine implementation choices. Work stays local; no commits or pushes.

Use three exact EMAX motor/prop test combinations, three Tattu 6S packs and three
estimated frames (27 combinations). Preserve synthetic fixtures. Manufacturer
static curves, motor mass and battery specifications are sourced; prop/ESC mass,
prop/ESC price, frames, inertia and avionics remain explicit assumptions. Use
regular displayed US prices as a dated snapshot, excluding taxes/shipping.

Alternatives: scalar peak replacement is simplest but loses measured power
behavior; full motor/battery dynamics requires unavailable calibration. Chosen
middle ground: sparse piecewise-linear static thrust/power maps, approximate
nominal-voltage scaling T~V²/P~V³, conservative full-power battery screening.
No dynamic voltage sag, connector certification, battery ageing or thermal model.
Reject supply-incompatible combinations; do not silently provide unsupported peaks.

Keep the existing request schema. A content-hashed vehicle model version pins
the immutable bench dataset; the adapter resolves that version's power profile
by component ID and verifies resolved voltage/thrust/power. Export the dataset
manifest with each study. A future portable curve-bearing contract is explicitly
deferred to the inner team; unknown bench versions must be rejected, never given
the synthetic energy formula.

Track registry: original figure eight, larger open course, tighter technical
course and technical course with one restricted opening. Geometry, reference,
collision objects, gate scoring and replay must use the same profile. Payload is
a passive centered mass; restricted gate is a precursor to delivery, not a
pickup/dropoff environment. Existing fixed controller and finite pace grid remain.
Version the backend when changing behavior while supporting old v2 replays.

Experiment runner: independent empty caches for exhaustive and evolutionary
(multiple optimizer seeds) under identical call caps; separately billed complete
enumeration oracle; fixed hardware and maximum-T/W comparisons from oracle data.
Report no-winner/unknown outcomes honestly; raw trials, BOM, convergence, energy,
cost, size and exact proof status remain available. Export JSON/CSV and scientific
plots. Reproduce at least one winning flight. No repeated deterministic simulator
seed is called robustness validation.

Next application: payload delivery through a narrow passage. Sweep payload and
opening independently before adding distance/endurance. Then add delivery poses,
dwell/dropoff, payload COM/shape, return energy and a narrow-short versus wide-long
route choice supplied by the inner planner. Success must require delivery and
collision-free completion, not just high T/W or gate crossing.
