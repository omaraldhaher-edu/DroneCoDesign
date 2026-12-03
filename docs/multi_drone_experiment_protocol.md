# Planned experiments for cooperative cave missions

This protocol extends the stable evaluator boundary in [master_goal.md](../master_goal.md). The single-vehicle native cave study supplies the sensing, continuous planning and contact-scoring baseline. The experiments below are proposed. They require a coupled MuJoCo plant before they can yield fleet results.

## Experiment 1. Load sharing through an oblique tunnel

Use two quadrotors with independent catalog builds, a passive payload and short cables. Sweep payload mass across the single-vehicle payload limit, tunnel clearance, and cable length. Admit only assemblies that satisfy total cost and thrust reserve. Test a rigid shared load first to verify inertia, contact and load accounting. Then use tension-only cable constraints, slack transitions and actuator limits. Do not place the flight planning waypoint at the payload's centre when checking rotor clearance. Score contacts for both drone envelopes, cables and cargo.

The mission starts in a staging chamber, requires pickup and hover confirmation, passes a measured tunnel, deposits the load, and returns. A centralized full-state controller records a performance reference. Compare distributed tracking with a common route, then distributed tracking using local estimates and bandwidth-limited messages. Reproduce a static hover, asymmetric load share, slack transition and an induced disturbance before ranking hardware. Record completion, energy per drone, end-to-end time, rotor saturation, minimum tension, maximum payload swing and collision or timeout phase.

## Experiment 2. Decide when scouting is worth paying for

Add a hidden bottleneck and two plausible corridors. Sample which corridor is blocked before each flight. Use an initially unknown map. In the two-vehicle case allow one vehicle to scout before pickup, when both remain available for loaded transit. In the three-vehicle case allow a dedicated scout while the other two carry. A team that needs both vehicles’ lift simultaneously keeps both carriers assigned during transit.

Compare these arms under the same mission rules, training budget and fleet cost cap:

| Arm | Team choice | Information |
| --- | --- | --- |
| Homogeneous | Identical carriers and simple relay rules | Local sensors and bounded messages |
| Assigned roles | Seek distinct carrier and scout builds | Same communication budget |
| Flexible roles | Search hardware and decide assignment from measured state | Same communication budget |
| No communication | Freeze the strongest heterogeneous build | Disable shared map and route messages |
| Full-map upper reference | Freeze the same hardware | Allow truth map only for this comparison |

Freeze the simulator and score definition before opening held-out layouts. Pair layout, observation noise, wind and link-loss seeds across arms. Report the rate of saved failures and conditional time and energy on shared completions. Record time when scouting began, route updates sent, communication delay and which vehicle actually performed each role. Credit specialization only if it persists across reserved forks and improves mission score against assigned-role and no-message controls. A drop in completion under sparse connectivity is informative.

## Contract and ordering

Create a separate fleet evaluator with a typed ordered roster of resolved vehicles, payload shape and attachment specs, team budget, observations/actions per vehicle and deterministic seed. Keep role selection and control inside the evaluator. Archive a manifest with code hashes, native collisions, raw per-vehicle telemetry, and explicit policy budget. Start with a two-carrier plant verification and a fixed controller. Search fleet hardware only after the fixed baseline completes the task and the two control arms reproduce under identical disturbances. Freeze the chosen plans, then test reserved layouts without retuning.
