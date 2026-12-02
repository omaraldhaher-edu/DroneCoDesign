# Co-design: an optimizer over the drone design, with an RL policy as the inner loop

**Status (Dec 2): preliminary.** These results use `cond_dr_s1`, the policy trained on the 20 catalog designs. A policy trained over the continuous design space (`cont_s0`) is training on Colab, and every number here will be re-run with it. The generalization caveat below explains why that matters.

## The loop

The optimizer (CMA-ES) proposes a design vector **x = (arm length, prop diameter, motor max thrust, battery energy)**. The design model, fitted to the teammates' parts catalog, turns it into a vehicle:
- mass, inertia, drag and gate clearance;
- max power and max current;
- parts cost.

The design-conditioned RL policy flies that vehicle on 33 flights: nominal plus 32 randomized scenarios (mass, thrust, motor lag, drag and wind, within the teammates' bounds). Three numbers go back to the optimizer:

| Feedback | Definition |
|---|---|
| Lap time | median lap over successful flights [s] |
| Energy | median electrical energy per lap [Wh], from the teammates' power model |
| Cost | parts cost [$] |

These are combined as J = lap / lap_ref + w_E · energy / energy_ref + w_C · cost / cost_ref, where the references are the fixed baseline drone flown by the same policy.

Penalties apply for:
- violating the teammates' constraints (cost ≤ $300, mass ≤ 1.5 kg, thrust-to-weight ≥ 2, motor power ≤ what the battery can supply);
- rotor overlap;
- not fitting through the 0.50 m gate;
- reliability under 95%;
- a battery that can't finish the race (R laps with a 10% reserve).

**Settings.** Four objective weightings (speed, balanced, budget, efficiency) × two race lengths (10 and 20 laps). Each run is 400 design evaluations.

**Validation.**
- The optimizer never sees the teammates' 40 held-out scenarios; the winners are re-flown on them.
- The winners are also flown in the teammates' MuJoCo simulator (nominal plus 3 held-out scenarios).

**Cost.** Each design evaluation (33 flights) takes about 0.06 s on a laptop CPU. All 8 optimizations take about 5 minutes; training the policy is the only GPU step.

## Results: 10-lap race

Held-out = nominal plus the 40 held-out scenarios (41 flights). The baseline is the fixed hardware (catalog rank 7) flown by the same RL policy.

| Design | Cost | Lap | Energy/lap | Laps per battery | Held-out | MuJoCo |
|---|---:|---:|---:|---:|---:|---:|
| Fixed baseline (rank 7) | $212 | 2.830 s | 1.60 Wh | 16.3 | 41/41 | 4/4, 2.826 s |
| **Optimum: speed** | $235 | **2.754 s (−2.7%)** | 1.41 Wh (−12%) | 15.3 | 41/41 | 4/4, 2.741 s |
| **Optimum: balanced** | **$188 (−11%)** | 2.924 s (+3.3%) | **1.20 Wh (−25%)** | 16.7 | 41/41 | 4/4, 2.908 s |
| **Optimum: budget** | **$184 (−13%)** | 2.965 s (+4.8%) | 1.21 Wh (−24%) | 18.4 | 40/41 | 4/4, 2.959 s |
| **Optimum: efficiency** | $194 | 2.986 s (+5.5%) | **1.16 Wh (−28%)** | **20.3** | 41/41 | 4/4, 2.974 s |

For reference, the teammates' tuned controller on the baseline drone laps in 5.754 s at 0.81 Wh/lap. With the same measured power curves, RL uses 1.42 Wh/lap: about 1.75× the energy for a lap 2.1× faster.

## Results: 20-lap race (the battery becomes a real trade-off)

The baseline lasts only 16.3 laps per battery, so it **fails the race requirement**. The optimizer grows the battery:

| Design | Battery | Cost | Lap | Energy/lap | Laps per battery | Held-out | MuJoCo |
|---|---:|---:|---:|---:|---:|---:|---:|
| Best catalog design (rank 4, 2200 mAh) | 48.8 Wh | $221 | 2.965 s | 1.68 Wh | 26.1 | 41/41 | 4/4 |
| **Optimum: speed** | **38.6 Wh** | $230 | **2.805 s (−5.4% vs catalog)** | 1.66 Wh | 20.9 | 41/41 | 4/4, 2.805 s |
| Optimum: balanced | 29.5 Wh | $185 | 3.014 s | 1.21 Wh | 21.9 | 41/41 | 4/4 |
| Optimum: budget | 27.2 Wh | $182 | 3.045 s | 1.17 Wh | 20.9 | 40/41 | 4/4 |
| Optimum: efficiency | 29.3 Wh | $220 | 2.906 s | 1.23 Wh | 21.4 | 39/41 | 3/4 |

Continuous design helps most where the catalog has a gap. The only packs large enough for 20 laps are the 2200 mAh ones, which are heavy. The optimizer picks a battery between the catalog sizes (about 39 Wh) and is 5.4% faster than the best catalog design.

## What the optimizer learned (plausibility check, roadmap Phase 4)

- **Speed:** bigger motors (thrust-to-weight 7.6) on a short frame, with a small battery for the short race.
- **Efficiency:** larger props driven by smaller motors. Momentum theory says power per newton of thrust falls with prop diameter.
- **Budget:** the smallest frame and motors that still meet the reliability requirement.
- **Longer race:** the battery grows only as far as the race needs (24 → 39 Wh for speed).

## Optimizer quality

Best J found with 400 evaluations (lower is better):

| Setting | CMA-ES | Random search | Best catalog design | Fixed baseline |
|---|---:|---:|---:|---:|
| speed, 10 laps | **0.966** | 0.981 | 0.997 | 1.000 |
| balanced, 10 laps | **1.844** | 1.944 | 1.922 | 2.000 |
| budget, 10 laps | **2.788** | 2.985 | 2.955 | 3.000 |
| efficiency, 10 laps | **2.514** | 2.601 | 2.728 | 3.000 |
| speed, 20 laps | **0.987** | 1.003 | 1.050 | 3.035 (fails race) |
| balanced, 20 laps | **1.887** | 1.944 | 2.052 | 4.035 (fails race) |
| budget, 20 laps | **2.789** | 2.985 | 3.129 | 5.035 (fails race) |
| efficiency, 20 laps | **2.558** | 2.683 | 2.967 | 5.035 (fails race) |

CMA-ES beats random search with the same budget, and beats every catalog design, in all 8 cases.

## Caveats (why these numbers are preliminary)

- **Policy generalization.** On 64 fresh random designs that all fit the gate with at least 3 cm per side, the catalog-trained policy is reliable on only **24/64**; 6 never lap. Failures cluster at small gate margins, long arms and lower thrust-to-weight: the designs this policy never trained on. The optimizer therefore only finds designs this policy happens to fly well. `cont_s0`, trained across 2048 continuous designs, addresses this, and `rl/generalization.py` measures the improvement.
- **Shared policy vs specialists.** On the catalog, per-design fine-tunes were 3–8% faster than the shared policy, and the ranking held. The finalists will get specialist fine-tunes for confirmation.
- **Energy.** For non-catalog parts the energy uses the teammates' generic power formula, which reads about 10% high against the measured curves on the baseline. The lap-energy comparisons are relative, within one model.
- **Scope.** One track (the 0.3 kg payload, 0.50 m gate figure-eight). No battery voltage sag. The design model is a smooth fit through 3 motors, 3 batteries and 3 frames.

## Files

- Code:
  - `rl/design_space.py`: design model and constraints;
  - `rl/codesign.py`: the optimizer;
  - `rl/codesign_report.py`: held-out and MuJoCo checks, figures;
  - `rl/generalization.py`: the unseen-design check.
- Results: `codesign/cond_dr_s1_laps10/` and `codesign/cond_dr_s1_laps20/`. Each holds `README.md` (tables), `tradeoffs.png`, `convergence.png`, `designs.png` and the JSON.

![trade-offs, 20-lap race](codesign/cond_dr_s1_laps20/tradeoffs.png)
![convergence, 10-lap race](codesign/cond_dr_s1_laps10/convergence.png)
