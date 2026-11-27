# Ten-minute presentation: task-driven drone co-design

This is an evolving simulation-only presentation. Use source-linked measured
results; distinguish nominal optimization, disturbed validation, and different
simulation fidelities. No hardware was built or flown.

| Time | Point | Evidence / visual |
|---|---|---|
| 0:00–0:50 | A task should select the drone, sensors and behavior together. Define mission constraints and hardware/behavior loops. | `master_goal.md` system diagram |
| 0:50–1:50 | Stable adapter, compatible component catalog, complete failure records and fair exhaustive/random/evolutionary budgets. | BOM and search convergence; sourced motor/prop and battery data |
| 1:50–3:00 | Controller and trajectory tuning changes conclusions about hardware. Show payload/opening maps, including empty regions and near ties. | `results/joint_tuning_v1/payload_gap.png`; 32 vs 96 proposal convergence |
| 3:00–4:20 | Faster nominal racing is fragile. Freeze plans, perturb the physical plant, then train a conservative pace on a separate split. | Frozen validation and retiming plots; report all successes, time and energy |
| 4:20–5:30 | A complete application changes the objective: pickup, load transition, narrow carry, delivery and return. | Delivery telemetry video, phase timeline, actual native mass/geometry transitions |
| 5:30–7:40 | Cave tasks make sensing matter: flat passage, vertical route, warm-target search/return; active depth works in darkness, thermal supplies bearings. | Cave task/budget map, sensor BOM, measured occupancy/path and native cutaway flight |
| 7:40–8:50 | What held-out layouts, sensor ablations and native verification support—and where the finite protocol fails. | Cave validation table and model-fidelity labels |
| 8:50–10:00 | Research contribution, limitations and next experiments. | Reliable co-design, actual SLAM/raw perception, richer delivery, cooperative transport |

## Supported claims

- The original outer-loop seam supports exhaustive, random and categorical
  evolutionary search, with cheap screening, full-request caches and complete
  failures. Complete enumeration proves only the finite model/protocol result.
- The 25-cell payload/opening sweep has 675 candidate trials, 6,048 joint-tuning
  physics rollouts, 16 feasible cells and nine static-empty cells. Median nominal
  hardware gain over the equally tuned fixed drone is 4.82%; gains are not
  uniformly robust, and some cases are near ties.
- Increasing four selected evaluations from 32 to 96 proposals still improves
  results. The heavy/narrow case improves 18.1%; continuous tuning is not settled.
- Original frozen racing plans are fragile under stipulated physical changes.
  Independent retiming raised observed completion from 3–7 to 12–20 of 20 on
  the new test split while slowing the completed laps. Neither hardware wins
  every reliability/time/energy trade-off.
- Native MuJoCo simulates full payload delivery and return. Nominal best times
  are 22.302 s through 0.43 m and 21.360 s through 0.50 m, versus fixed hardware
  22.514 s and 22.354 s. This transfer study adds three delivery paces per vehicle.
- Cave sensing is a raycast/recognition surrogate with measured mapping and
  online planning. Native verification retimes those sensor-generated waypoints
  with state-feedback control. Keep those two fidelities separately labeled.
- The final cave campaign tests 384 hardware candidates with 3,456 shared-behavior
  training rollouts and three noise seeds per proposal. All nine nominal winner
  routes complete native contact-free verification. The $450 bright search can
  use fixed RGB plus 2D lidar; dark search needs a different sensing stack under
  the stipulated recognition model. Three training seeds do not establish layout
  generalization: selected passage designs complete 8/8 fresh cases, while search
  and vertical winners complete 3–6/8 and 4/8. Include these negative results.

## Claims to avoid

Do not say the drone is real-world optimal, manufacturer-calibrated in flight,
globally trajectory-optimal, trained entirely from onboard sensors, running
actual lidar SLAM or thermal image segmentation, or autonomously deploying to a
physical cave. No cooperative cable/load dynamics or emergent fleet roles are
implemented. Hardware prices, frames, compute and several sensor models retain
explicit engineering assumptions.

## Demo recovery

Keep the short MP4s available locally, with a saved source request and verifier
command beside each. A live viewer is optional; the evidence must remain
inspectable without a renderer or network. Show measured paths together with
the true geometry for audit, while explaining that the planner never received
that geometry. Do not hide failed candidates or slower reliable behavior.
