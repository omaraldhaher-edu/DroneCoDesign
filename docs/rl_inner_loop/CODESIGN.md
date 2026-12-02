# Co-design: an optimizer over the drone design, with an RL policy as the inner loop

Results as of Dec 2. Main policy: `cont_s1`. Replicate: `cont_s0`. Earlier catalog-only policy: `cond_dr_s1`, shown for comparison. A longer-trained policy (`cont_long`) and a larger one (`cont_big`) are in progress.

## The loop

1. **The optimizer (CMA-ES) proposes a design vector** x = (arm length, prop diameter, motor max thrust, battery energy).
2. **The design model** (`rl/design_space.py`, fitted to the teammates' parts catalog) turns x into a vehicle: mass, inertia, drag, gate clearance, max power and current, and parts cost.
3. **One design-conditioned RL policy flies it** on 33 flights: nominal plus 32 randomized scenarios (mass, thrust, motor lag, drag and wind, within the teammates' bounds).
4. **Feedback to the optimizer:**
   - median lap time;
   - median electrical energy per lap (the teammates' power model);
   - parts cost;
   - reliability.

**Objective.** J = lap / lap_ref + w_E · energy / energy_ref + w_C · cost / cost_ref, where the references are the fixed baseline drone flown by the same policy.

**Penalties** apply for:
- violating the teammates' constraints (cost ≤ $300, mass ≤ 1.5 kg, thrust-to-weight ≥ 2, motor power ≤ battery supply);
- rotor overlap;
- not fitting through the 0.50 m gate;
- reliability under 95%;
- a battery that can't finish an R-lap race with a 10% reserve.

**Settings.** Four weightings: speed (0, 0), balanced (0.5, 0.5), budget (0, 2) and efficiency (2, 0). Two race lengths: 10 and 20 laps. Each optimization is 400 designs.

**Validation.**
- The optimizer never sees the teammates' 40 held-out scenarios; the winners are re-flown on them.
- The winners are also flown in the teammates' MuJoCo simulator (nominal plus 3 held-out scenarios).

**Compute.**
- Training the policy: about 13 minutes on a Colab GPU (1 billion steps).
- Each design evaluation: about 0.06 s on a laptop CPU, so the 8 optimizations for one policy take about 5 minutes.

## Step 1: the inner loop must generalize to new designs

![generalization](codesign/generalization.png)

The same 64 random designs were used for every policy. None of them is in any training set, and each fits the gate with at least 3 cm to spare per side.

| Policy | Trained on | Mean held-out success | Designs ≥95% reliable | Never lap | Median lap |
|---|---|---:|---:|---:|---:|
| `cond_dr_s1` | 20 catalog designs | 67% | 24/64 | 6 | 3.022 s |
| `cont_s0` | 2048 sampled continuous designs | 90% | 45/64 | 0 | 2.925 s |
| `cont_s1` | 2048 sampled continuous designs | **97%** | **55/64** | 0 | **2.897 s** |

A policy trained only on catalog designs can't score arbitrary designs, and the optimizer would just favour designs it happens to fly well. Training across the continuous design space fixes most of this. The gap between the two seeds (45 vs 55) is training noise, which longer training should reduce.

## Step 2: co-design results, 10-lap race (`cont_s1`)

Changes are relative to the baseline drone (catalog rank 7) flown by the same policy: 2.829 s, 1.54 Wh per lap, $212. Held-out = nominal plus 40 held-out scenarios (41 flights).

| Optimum | Arm / prop / motor / battery | Lap | Energy/lap | Cost | Held-out | MuJoCo |
|---|---|---:|---:|---:|---:|---:|
| **Speed** | 0.133 m / 0.141 m / 21.8 N / 31 Wh | **2.637 s (−6.8%)** | 2.09 Wh (+36%) | $274 (+29%) | 41/41 | 4/4, 2.629 s |
| **Balanced** | 0.112 / 0.158 / 11.0 / 15 | 3.013 s (+6.5%) | 0.86 Wh (−44%) | $184 (−13%) | 40/41 | 4/4 |
| **Budget** | 0.095 / 0.124 / 11.0 / 15 | 2.951 s (+4.3%) | 1.06 Wh (−31%) | **$171 (−19%)** | 41/41 | 4/4 |
| **Efficiency** | 0.122 / 0.173 / 11.0 / 15 | 3.061 s (+8.2%) | **0.80 Wh (−48%)** | $192 (−9%) | 41/41 | 4/4 |
| Best catalog design (rank 12 for speed) | catalog | 2.778 s (−1.8%) | 1.55 Wh | $220 | 41/41 | 4/4 |

**Replicate (`cont_s0`), same settings, changes against its own baseline:**
- speed: −7.9% lap time;
- balanced: −39% energy and −19% cost, for +3.4% lap time;
- budget: −19% cost;
- efficiency: −46% energy, for +5.7% lap time.

The design choices point the same way in both seeds.

For reference, the teammates' tuned controller on the baseline drone laps in 5.754 s.

## Step 3: 20-lap race, where the battery becomes a real trade-off (`cont_s1`)

The baseline lasts only about 16.5 laps per battery, so it **fails** the race requirement.

| Design | Battery | Lap | Energy/lap | Cost | Laps per battery | Held-out | MuJoCo |
|---|---:|---:|---:|---:|---:|---:|---:|
| Best catalog design (rank 4, 2200 mAh) | 48.8 Wh | 2.956 s | 1.72 Wh | $221 | 25.5 | 41/41 | 4/4 |
| **Optimum: speed** | 45.1 Wh | **2.699 s (−8.7% vs catalog)** | 1.86 Wh | $268 | 21.8 | 40/41 | 4/4 |
| Optimum: balanced | 20.2 Wh | 3.070 s | 0.86 Wh | $190 | 21.2 | 41/41 | 4/4 |
| Optimum: budget | 32.7 Wh | 3.155 s | 1.33 Wh | $180 | 22.1 | 39/41 | 4/4 |
| Optimum: efficiency | 19.2 Wh | 3.087 s | 0.83 Wh | $194 | 20.9 | 41/41 | 4/4 |

In the replicate (`cont_s0`), the speed optimum is 2.731 s with a 47.9 Wh battery, 7.7% faster than the best catalog design.

**The coupling the optimizer found:** an efficient airframe (big props, small motors) uses so little energy per lap that it finishes 20 laps on a **20 Wh** battery. The fast airframe needs **45 Wh**, so its extra power costs battery mass too. Only a joint search over propulsion and battery finds this.

## What the optimizer learned (plausibility check)

- **Speed:** maximum motor thrust (thrust-to-weight about 8, at the top of the motor range), a medium arm, and a battery only as large as the race needs.
- **Efficiency:** the largest props driven by the smallest motors (momentum theory: power per newton falls with prop diameter), with the smallest battery that finishes the race.
- **Budget:** the smallest frame and motors.
- **Longer race:** the battery grows only for designs that use a lot of energy.

**Several optimum designs sit on the edge of the search box** (motor 11 or 22 N, battery 15 Wh). Those bounds come from the catalog's part range, so the true optimum may lie beyond them.

## Optimizer quality

Best J found with 400 evaluations (lower is better). The baseline fails the 20-lap requirement in every setting.

| Policy, race | Setting | CMA-ES | Random search | Best catalog | Baseline |
|---|---|---:|---:|---:|---:|
| `cont_s1`, 10 laps | speed | **0.935** | 0.946 | 0.989 | 1.000 |
|  | balanced | **1.784** | 1.834 | 1.914 | 2.000 |
|  | budget | **2.663** | 2.870 | 2.950 | 3.000 |
|  | efficiency | **2.138** | 2.288 | 2.722 | 3.000 |
| `cont_s1`, 20 laps | speed | **0.955** | 0.978 | 1.054 | 2.795 |
|  | balanced | **1.818** | 1.935 | 2.079 | 3.795 |
|  | budget | **2.816** | 2.958 | 3.131 | 4.795 |
|  | efficiency | **2.177** | 2.613 | 3.071 | 4.795 |

Across all 16 runs with the continuous policies, CMA-ES beat the best catalog design 16/16 times and random search 15/16 times. The exception is `cont_s0`, 20 laps, speed: random 0.963 vs CMA-ES 0.970.

**MuJoCo:** every co-design winner and reference flew its 4/4 MuJoCo flights, with lap times within 0.02 s of JAX.

## A better inner loop changes the co-design answer

Same optimizer and objective, only the policy differs; 10-lap race, against each policy's own baseline:

| Policy | Speed optimum | Efficiency optimum | Budget optimum |
|---|---:|---:|---:|
| `cond_dr_s1` (catalog-trained) | −2.7% lap time | −28% energy | −13% cost |
| `cont_s1` (continuous-trained) | **−6.8%** lap time | **−48%** energy | **−19%** cost |

The catalog-trained policy couldn't reliably fly the designs at the edges of the space (very large props, small motors, maximum thrust), so the optimizer avoided them. **The quality of the inner-loop controller limits what co-design can find.** That's the roadmap's main risk, now measured.

## Caveats

- **Shared policy vs specialists.** On catalog designs, per-design fine-tunes were 3–8% faster than the shared policy, and the ranking held. Next step: specialist fine-tunes of the winners.
- **Energy model.** For non-catalog parts, energy uses the teammates' generic power formula. It reads about 10% high against the measured curves on the baseline, so the comparisons are relative within one model. With the measured curves, RL on the baseline uses 1.42 Wh/lap against the tuned controller's 0.81 Wh: 1.75× the energy for a 2.1× faster lap.
- **Scope.**
  - One track (the 0.3 kg payload, 0.50 m gate figure-eight).
  - No battery voltage sag, so a small battery has no performance penalty beyond capacity. That's one reason the efficient designs choose 15 Wh.
  - The design model is a smooth fit through 3 motors, 3 batteries and 3 frames, and the optimizer pushes some variables to its bounds.

## Files

- Code:
  - `rl/design_space.py`: design model and constraints;
  - `rl/codesign.py`: the optimizer;
  - `rl/codesign_report.py`: held-out and MuJoCo checks, figures;
  - `rl/generalization.py`: the unseen-design check.
- Results, one folder per policy and race length: `codesign/<policy>_laps<R>/`. Each holds `README.md` (tables), `tradeoffs.png`, `convergence.png`, `designs.png` and the JSON. The generalization result is `codesign/generalization.{png,json}`.

![trade-offs, 20-lap race, cont_s1](codesign/cont_s1_laps20/tradeoffs.png)
![optimal designs, 10-lap race, cont_s1](codesign/cont_s1_laps10/designs.png)
![convergence, 10-lap race, cont_s1](codesign/cont_s1_laps10/convergence.png)
