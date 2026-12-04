# Co-design: an optimizer over the drone design, with an RL policy as the inner loop

Results as of Dec 2.
- **Main policy: `cont_big`** (512×512 network, 3 billion training steps).
- Comparison policies:
  - `cont_long` (256×256, 3B steps);
  - `cont_s0` and `cont_s1` (256×256, 1B steps);
  - the earlier catalog-only policy `cond_dr_s1`.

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
- Training a policy on a Colab GPU:
  - 1 billion steps: about 13 min;
  - 3 billion steps: 38 min (256×256 network) or 78 min (512×512, L4 GPU).
- Each design evaluation: about 0.06–0.1 s on a laptop CPU, so the 8 optimizations for one policy take 5–8 minutes.

## Step 1: the inner loop must generalize to new designs

![generalization](codesign/generalization.png)

The same 64 random designs were used for every policy. None of them is in any training set, and each fits the gate with at least 3 cm to spare per side.

| Policy | Trained on | Network, steps | Mean held-out success | Designs ≥95% reliable | Never lap | Median lap |
|---|---|---|---:|---:|---:|---:|
| `cond_dr_s1` | 20 catalog designs | 256×256, 1B | 67% | 24/64 | 6 | 3.022 s |
| `cont_s0` | 2048 sampled continuous designs | 256×256, 1B | 90% | 45/64 | 0 | 2.925 s |
| `cont_s1` | 2048 sampled continuous designs | 256×256, 1B | 97% | 55/64 | 0 | 2.897 s |
| `cont_long` | 2048 sampled continuous designs | 256×256, 3B | **99.5%** | **63/64** | 0 | 2.877 s |
| `cont_big` | 2048 sampled continuous designs | 512×512, 3B | **99.4%** | **63/64** | 0 | **2.625 s** |

Three things matter here:
- **Training across the continuous design space** is what lets the policy score arbitrary designs. A catalog-only policy flies only 24 of the 64 designs reliably, so the optimizer would just favour designs it happens to fly well.
- **Longer training** mainly buys reliability. It takes the policy from 45–55 to 63 designs, with lap time about 1% better.
- **A larger network** buys speed. Paired design by design, `cont_big` is faster than `cont_long` on **all 64** designs, by a median of 8.4%, and 9.2% faster than `cont_s1`.

## Step 2: co-design results, 10-lap race (`cont_big`)

Changes are relative to the baseline drone (catalog rank 7) flown by the same policy: 2.474 s, 1.73 Wh per lap, $212. Held-out = nominal plus 40 held-out scenarios (41 flights).

| Optimum | Arm / prop / motor / battery | Lap | Energy/lap | Cost | Held-out | MuJoCo |
|---|---|---:|---:|---:|---:|---:|
| **Speed** | 0.116 m / 0.146 m / 21.3 N / 29 Wh | **2.232 s (−9.8%)** | 2.15 Wh (+24%) | $257 (+21%) | 38/41 | 4/4, 2.227 s |
| **Balanced** | 0.096 / 0.135 / 11.9 / 15 | 2.541 s (+2.7%) | 1.16 Wh (−33%) | $177 (−16%) | 41/41 | 4/4 |
| **Budget** | 0.095 / 0.119 / 11.0 / 15 | 2.637 s (+6.6%) | 1.22 Wh (−30%) | **$171 (−19%)** | 41/41 | 4/4 |
| **Efficiency** | 0.130 / 0.184 / 11.0 / 15 | 2.819 s (+14%) | **0.81 Wh (−53%)** | $198 (−6%) | 38/41 | 4/4 |
| Best catalog design (rank 10) | catalog | 2.423 s (−2.1%) | 1.51 Wh | $207 | 41/41 | 4/4 |

For reference, the teammates' tuned controller on the baseline drone laps in 5.754 s. **Better training plus co-design together** take the lap from 2.829 s (`cont_s1` on the baseline) to 2.232 s (`cont_big` on its speed optimum), **21% faster**.

## Step 3: 20-lap race, where the battery becomes a real trade-off (`cont_big`)

The baseline lasts only about 15 laps per battery, so it **fails** the race requirement.

| Design | Battery | Lap | Energy/lap | Cost | Laps per battery | Held-out | MuJoCo |
|---|---:|---:|---:|---:|---:|---:|---:|
| Best catalog design (rank 4, 2200 mAh) | 48.8 Wh | 2.665 s | 1.90 Wh | $221 | 23.2 | 41/41 | 4/4 |
| **Optimum: speed** | 54.2 Wh | **2.392 s (−10.2% vs catalog)** | 2.38 Wh | $251 | 20.5 | 41/41 | 4/4 |
| Optimum: balanced | 21.9 Wh | 2.779 s | 0.95 Wh | $188 | 20.7 | 41/41 | 4/4 |
| Optimum: budget | 26.3 Wh | 2.773 s | 1.14 Wh | $176 | 20.7 | 41/41 | 4/4 |
| Optimum: efficiency | 19.1 Wh | 2.851 s | 0.83 Wh | $199 | 20.6 | 41/41 | 4/4 |

**The coupling the optimizer found:** an efficient airframe (big props, small motors) uses so little energy per lap that it finishes 20 laps on a **19 Wh** battery. The fast airframe needs **54 Wh**, close to the top of the battery range, so its extra power costs battery mass too. Every optimum sizes its battery to just over 20 laps. Only a joint search over propulsion and battery finds this.

## The result holds across policies

Same optimizer and objective; only the policy differs. Each change is against that policy's own baseline, using held-out numbers.

| Policy | Reliable unseen designs | 10 laps: speed | 10 laps: efficiency | 10 laps: budget | 20 laps: speed vs best catalog |
|---|---:|---:|---:|---:|---:|
| `cond_dr_s1` (catalog-trained) | 24/64 | −2.7% lap | −28% energy | −13% cost | — |
| `cont_s0` | 45/64 | −7.9% | −46% | −19% | −7.7% |
| `cont_s1` | 55/64 | −6.8% | −48% | −19% | −8.7% |
| `cont_long` | 63/64 | −9.7% | −56% | −19% | −6.8% |
| `cont_big` | 63/64 | **−9.8%** | −53% | −19% | **−10.2%** |

- **The catalog-trained policy couldn't reliably fly the designs at the edges of the space** (very large props, small motors, maximum thrust), so the optimizer avoided them. Once the policy generalizes, the gains roughly double. **The quality of the inner-loop controller limits what co-design can find.** That's the roadmap's main risk, now measured.
- **Robust conclusions,** the same for all four continuous policies:
  - the speed optimum uses maximum motor thrust;
  - the efficiency optimum is the largest prop on the smallest motor (about 0.13 m arm, 0.18 m prop, 11 N), with the smallest battery that finishes the race;
  - the budget optimum is the smallest frame and motor, about $171 (−19%).
- **The speed optimum's geometry depends on the policy.** `cont_long` picked a 0.095 m arm and 0.111 m prop; `cont_big` picked 0.116 m and 0.146 m. The speed landscape is flat in geometry once thrust is maxed out.

## Optimizer quality

Best J found with 400 evaluations, `cont_big` (lower is better). The baseline fails the 20-lap requirement in every setting.

| Race | Setting | CMA-ES | Random search | Best catalog | Baseline |
|---|---|---:|---:|---:|---:|
| 10 laps | speed | **0.908** | 0.928 | 0.980 | 1.000 |
|  | balanced | **1.774** | 1.832 | 1.901 | 2.000 |
|  | budget | **2.671** | 2.893 | 2.937 | 3.000 |
|  | efficiency | **2.061** | 2.215 | 2.708 | 3.000 |
| 20 laps | speed | **0.966** | 0.980 | 1.076 | 3.700 |
|  | balanced | **1.841** | 1.943 | 2.086 | 4.700 |
|  | budget | **2.784** | 2.977 | 3.159 | 5.700 |
|  | efficiency | **2.107** | 2.388 | 3.010 | 5.700 |

Across all 32 runs with the four continuous policies:
- CMA-ES beat the best catalog design 32/32 times.
- CMA-ES beat random search 31/32 times. The exception is `cont_s0`, 20 laps, speed: random 0.963 vs CMA-ES 0.970.

**MuJoCo:** every co-design winner and reference flew its 4/4 MuJoCo flights, with lap times within 0.04 s of the JAX held-out median.

## Is the speed optimum just "lighter and more thrust"?

The concern is that the speed goal reduces to "less mass, more thrust". We tested it in two design spaces. Both answers agree: **for lap time on this track, yes.**

**4-D space (`cont_big`, 10 laps, baseline 2.474 s held-out).**

| speed search | held-out lap | vs baseline |
|---|---:|---:|
| free | 2.232 s | −9.8% |
| motor fixed at baseline (15.4 N) | 2.346 s | −5.2% (gets there by shedding mass: T/W 7.25) |
| thrust-to-weight fixed at baseline (6.66) | 2.438 s | −1.5% |

**5-D space with arm angle (30–60°) and attitude-aware gate fit (`angle_big`, `angle_big_s1`).** The angle splits roll and pitch inertia and changes how the frame fits through a gate, which gives the speed goal a geometric trade-off it can use. Same-policy comparisons, 10 laps, held-out lap:

| speed search | angle_big | angle_big_s1 |
|---|---:|---:|
| baseline drone | 2.482 s | 2.493 s |
| free (angle chosen) | 2.293 s (46.0°) | 2.258 s (42.8°) |
| angle fixed at 45° | 2.261 s | 2.248 s |
| T/W fixed, angle free | 2.464 s (49.0°) | 2.456 s (38.3°) |
| T/W fixed, angle 45° | 2.460 s | 2.469 s |

- With thrust-to-weight held, the free angle gains nothing over 45°: the differences are ±0.01 s, and the chosen angle swings from 38° to 49° between policies, which points to a flat objective.
- Freeing the angle doesn't beat fixing it at 45°. The larger space just spends the same 400-evaluation budget less efficiently.
- Every unconstrained optimum, for every goal, lands at 41–47°.
- **Regression over every reliable design CMA-ES evaluated:**

  | designs | n | R², T/W only | R², + all geometry |
  |---|---:|---:|---:|
  | 4-D (`cont_big`) | 3,032 | 0.992 | 0.997 |
  | angle space (both policies) | 3,632 | 0.990 | 0.994 (adding (angle−45)² changes nothing) |

  Residual sd is about 20 ms, against a lap-time spread of about 230 ms.

**Takeaway.** Within this model, the speed goal is a thrust-to-weight problem, and the arm angle doesn't change that. The co-design is non-trivial in the other goals:
- **energy:** the largest prop on the smallest motor, which follows from momentum theory;
- **20-lap race:** battery size trades endurance against mass;
- **balanced:** both at once.

Geometry could start to matter for speed with a tighter track or narrower gates, gate-orientation constraints, prop-wash, or a voltage-sag model. Those are not in the current sim.

**Arm-angle results, full goals.** `codesign/angle_big_laps{10,20}` and `codesign/angle_big_s1_laps{10,20}` contain the full goal set.
- They reproduce the 4-D findings at 10 laps: speed −8% and −9% lap time, efficiency −48% and −54% energy.
- CMA-ES beat random search in all 18 angle-space searches.
- It beat the best catalog design in all 12 unconstrained searches. In the T/W-fixed runs the catalog isn't held to T/W 6.66, so it can be faster.
- **MuJoCo:** every optimum flew 4/4. The `angle_big` policy crashes the baseline drone in 1 of 4 MuJoCo flights.
- **Generalization (64 unseen 5-D designs):**
  - `angle_big_s1`: 60/64 reliable, median lap 2.650 s;
  - `angle_big`: 35/64 reliable at the same lap time (seed variance, see `codesign/generalization_angle.json`).
  - The oriented-gate task is harder than the 4-D one: `cont_big` reached 63/64.

## Caveats

- **Held-out reliability of some optima.** A few optima pass the 95% requirement on the optimizer's 33 scenarios but reach only 37–38/41 (90–93%) on the held-out set. The optimizer slightly overfits its scenario sample. Examples: `cont_big` speed and efficiency at 10 laps, and `cont_long` efficiency. A larger scenario set, or re-checking the top candidates on fresh scenarios, would fix this.
- **Shared policy vs specialists.** On catalog designs, per-design fine-tunes were 3–8% faster than the shared policy, and the ranking held. Next step: specialist fine-tunes of the winners.
- **Energy model.** For non-catalog parts, energy uses the teammates' generic power formula. It reads about 10% high against the measured curves on the baseline, so the comparisons are relative within one model. With the measured curves, RL on the baseline uses 1.42 Wh/lap (`cont_s1`-era policy) against the tuned controller's 0.81 Wh.
- **Scope.**
  - One track (the 0.3 kg payload, 0.50 m gate figure-eight).
  - No battery voltage sag, so a small battery has no performance penalty beyond capacity. That's one reason the efficient designs choose 15 Wh.
  - The design model is a smooth fit through 3 motors, 3 batteries and 3 frames. Several optima sit at the box bounds: motor 11 or 22 N, battery 15 Wh, and about 54 of 55 Wh for the 20-lap speed design.

## Files

- Code:
  - `rl/design_space.py`: design model and constraints;
  - `rl/codesign.py`: the optimizer;
  - `rl/codesign_report.py`: held-out and MuJoCo checks, figures;
  - `rl/generalization.py`: the unseen-design check.
- Results, one folder per policy and race length: `codesign/<policy>_laps<R>/`. Each holds `README.md` (tables), `tradeoffs.png`, `convergence.png`, `designs.png` and the JSON. The generalization result is `codesign/generalization.{png,json}`.
- Training configs and metrics: `results/run_data/<policy>/`.

![trade-offs, 20-lap race, cont_big](codesign/cont_big_laps20/tradeoffs.png)
![optimal designs, 10-lap race, cont_big](codesign/cont_big_laps10/designs.png)
![convergence, 10-lap race, cont_big](codesign/cont_big_laps10/convergence.png)
