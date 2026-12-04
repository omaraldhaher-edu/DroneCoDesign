# RL inner loop: results (Colab runs of Nov 29–30, 2026)

**Question.** Does the hardware ranking change when the controller is a learned policy instead of the teammates' 32-rollout tuned cascaded controller?

**Answer: yes.**

- Under RL, lap time is ordered almost entirely by thrust-to-weight (Spearman ρ = −0.996).
- Under the tuned controller, lap time is not ordered by thrust-to-weight (ρ = +0.30).
- The two rankings disagree (ρ = −0.24 over the 14 designs both complete).
- The tuned controller's best design (rank 1, a 6" frame with a 2200 mAh pack) is 12th of 14 under RL, 0.24 s behind the RL best. That is 3× the noise floor.
- Per-design fine-tuning widens the gap. The fixed baseline (rank 7) reaches 2.74 s, against 3.05 s for the tuned controller's top two. MuJoCo confirms this on every scenario flown.
- RL also exposes a hard geometric limit that the tuned controller hides: 7" frames don't fit the 0.50 m gate at racing speed.

Setup, scope and plan: [PLAN.md](PLAN.md). Work log: [WORKLOG.md](WORKLOG.md). The raw JSON for each run is in [results/run_data/](results/run_data/). The per-design table is [results/comparison.md](results/comparison.md).

![RL vs tuned](results/rl_vs_tuned.png)

**Demo.** The same rank-7 drone flown by both controllers in the teammates' MuJoCo simulator, with the lap clocks aligned at gate 0. The still is the moment the RL drone (blue) finishes its 2.75 s lap; the tuned drone (white) is about halfway round. Videos: [media/race_r7.mp4](media/race_r7.mp4) (lap-aligned) and [media/race_r7_from_takeoff.mp4](media/race_r7_from_takeoff.mp4) (from takeoff). To regenerate: `python -m rl.render_race rl/runs/drone_rl_runs/ft_r7_s0 --rank 7`, and add `--align start` for the takeoff version.

![race](results/race_r7.png)

## What was run (Colab T4, about 540 k env-steps/s)

| Run | Designs | Physics | Steps | Wall time |
|---|---|---|---:|---:|
| `m1_nominal_s0` | rank 7 (fixed hardware) | nominal | 150 M | 5 min |
| `m1_dr_s0..s4` | rank 7 | randomized (teammates' i.i.d. bounds) | 200 M each | 7 min each |
| `cond_dr_s0`, `cond_dr_s1` | all 20, one design-conditioned policy | randomized | 600 M each | 19 min each |
| `ft_r1_s0` | rank 1, warm start from `cond_dr_s0` | randomized | 60 M | 2 min |

**Evaluation.** All lap times are deterministic-policy laps from the standard start, scored with the ordered-gate lap rule and an aperture shrunk by the airframe radius. "Held-out" means the teammates' 40 scenarios (seeds 3001–3040).

## M1: fixed hardware (rank 7). Go criterion met.

| Seed | Nominal lap [s] | Held-out laps | Held-out median [s] |
|---|---:|---:|---:|
| 0 | 4.862 | 39/40 | 4.898 |
| 1 | 9.909 | 39/40 | 9.904 |
| 2 | 3.372 | 40/40 | 3.394 |
| 3 | 7.549 | 40/40 | 7.572 |
| 4 | 3.375 | 40/40 | 3.405 |
| *tuned controller* | *5.754* | *33/40 (at its retimed 6.85 s target pace)* | |

- **Reliability.** All 5 seeds are reliable: 198 of 200 held-out flights complete.
- **Lap-time spread.** The spread between seeds (3.4–9.9 s) is **not** a noise floor. Every run's lap time was still falling at the last checkpoint. The seeds found laps at different times and were cut off at different points of convergence. Seeds 2 and 4 converged to the same 3.37 s.
- **Nominal-only run.** `m1_nominal_s0` never completed a lap in its 150 M steps; it stayed in the narrow-gate stall for most of training. Randomized training also widens the narrow gate in 50% of episodes, which acts as a curriculum. Without that, nominal training learns more slowly. Use randomized training.

## Conditioned policy: all 20 designs

| Design group | Nominal laps (2 seeds) | RL held-out | RL lap [s] | Tuned lap [s] |
|---|---|---:|---:|---:|
| 12 designs with 5"/6" frames (ranks 1, 2, 4, 6–14) | all laps | 79–80/80 each | 2.90–3.13 | 4.07–6.06 |
| 7" frames with 2207 motors (ranks 3, 5, 15–18) | 2 of 6 designs on both seeds | 16–37/80 | 3.31–3.38 | 5.50–6.89 |
| 7" frames with 2807 motors (ranks 19, 20) | none | 0/80 | — | 7.95, 9.10 |

**Noise floor.** The two conditioned seeds rank designs almost identically (ρ = 0.947). Seed 1 is uniformly 0.12 s faster on every design. Once that common offset is removed, the design-level difference between seeds has a standard deviation of 0.055 s, so the noise per seed is about 0.04 s. Gaps under 0.08 s (2× the noise floor) are called ties.

**Ranking.**

- **The RL best is a tie among eight light 5"/6" designs:** tuned ranks 8, 7, 10, 12, 9, 14, 11 and 13, at 2.90–2.95 s. All have high thrust-to-weight (6.3–6.9) and a 1050 or 1300 mAh pack. **The fixed-hardware baseline (rank 7) is in this tied group.**
- **The tuned controller's top two** (ranks 1 and 2: 6" frame, 2200 mAh, thrust-to-weight 5.5–5.6) are 11th and 12th under RL, at 3.09–3.13 s. That is 0.19–0.24 s behind the RL best, which is outside the tie band.
- Across all designs, RL lap time is ordered by thrust-to-weight (ρ = −0.996). The tuned controller's lap time is not (ρ = +0.30), and the tuned and RL rankings disagree (ρ = −0.24).

**Interpretation.** The tuned cascaded controller doesn't reach the vehicle's limits, so its ranking reflects how well a fixed gain structure suits each airframe, not what each airframe can do. A policy that flies at the limit makes the "obvious" physics visible: the lightest, highest-thrust-to-weight build wins, and extra battery is only weight.

**Speed.** On the fixed hardware, the conditioned policy laps in **2.81 s (seed 1) against the tuned 5.754 s, 51% faster**, with 80/80 held-out laps. The tuned controller's 33/40 held-out laps are at a slower retimed pace.

**Gate margin determines RL reliability.** The narrow gate's half-opening is 0.25 m. Subtracting the airframe clearance leaves:

| Frame | Margin per side |
|---|---:|
| 5"/6" frames | 6–8 cm |
| 7" frames with 2207 motors | 3–3.7 cm |
| 7" frames with 2807 motors | 1.1 cm |

Held-out success falls in that order: 100%, then 20–46%, then 0% (right panel of the figure). The tuned controller gets 7" frames through by flying them slowly (5.5–9.1 s laps). The RL objective rewards speed, so it won't trade 2 s of lap time for that margin. For co-design, gate clearance is a binding constraint under an aggressive controller, but not under a conservative one.

## Sim-to-sim check (MuJoCo, the teammates' scorer)

The `cond_dr_s1` best checkpoint was flown in the teammates' `create_sim` → `apply_scenario` → `run_flight` (CPU MuJoCo, real contacts). Designs flown: ranks 7, 8, 4, 1, 2, 5 and 15, each nominal plus held-out 3001–3005.

- **41/42 flights complete the ordered lap.** The one failure is rank 15 on held-out 3004, a collision.
- MuJoCo nominal lap times match JAX within 0.0–0.08 s: rank 7 2.814 vs 2.814; rank 8 2.826 vs 2.826; rank 4 2.946 vs 2.946; rank 1 3.136 vs 3.088; rank 5 3.352 vs 3.273. The design ordering is identical.
- Rank 5 was 25/40 held-out in JAX but 6/6 in MuJoCo. This is consistent with the Day 1 finding that JAX's spherical collision check is stricter than MuJoCo's geometry, so the JAX reliability numbers are conservative.

## Per-design fine-tunes (D3.2)

Each fine-tune is a 60 M-step warm start from `cond_dr_s0` with lr 1e-4 and 2 seeds. The finalists were the notebook defaults: the tuned controller's top two (ranks 1 and 2), the fixed baseline (rank 7), and the worst design (rank 20). Rank 8, the RL best, wasn't fine-tuned; rank 7 is in the same tied group.

| Rank | Conditioned policy, nominal [s] (seed 0 / seed 1) | Fine-tune, nominal [s] (seed 0 / seed 1) | Fine-tune held-out | Fine-tune held-out median [s] |
|---|---:|---:|---:|---:|
| 7 (fixed hardware) | 2.982 / 2.814 | **2.753 / 2.725** | 40/40, 39/40 | 2.763, 2.764 |
| 1 (tuned best) | 3.181 / 3.088 | 3.055 / 3.049 | 40/40, 26/40 | 3.059, 3.054 |
| 2 (tuned 2nd) | 3.138 / 3.040 | 3.035 / 3.065 | 39/40, 38/40 | 3.053, 3.072 |
| 20 (7", 2807) | collision / collision | collision / collision | 0/40, 0/40 | — |

- **Specializing widens the gap.** Rank 7 gains about 0.24 s from fine-tuning, against about 0.10 s for ranks 1 and 2. After fine-tuning, the tuned controller's top designs are **0.30 s slower** than the fixed baseline. That is about 4× the tie band, and the fine-tune seeds agree within 0.03 s.
- **Rank 20 can't be fixed by more training.** Both seeds stop at gate 2 (the narrow gate) for all 60 M steps, which is consistent with its 1.1 cm margin per side.
- **MuJoCo agrees.** Five fine-tunes were flown in the teammates' simulator (`ft_r7_s0/s1`, `ft_r1_s0/s1`, `ft_r2_s0`), nominal plus held-out 3001–3005: **30/30 laps complete**. Nominal times match JAX within 0.012 s. On every scenario, rank 7 is 0.27–0.33 s faster than ranks 1 and 2: for example, 2.72–2.85 s against 3.01–3.16 s.
- **A best-checkpoint caveat.** `ft_r1_s1`'s best checkpoint was chosen on one nominal lap. On held-out it collides in 14/40 flights, while seed 0 completes 40/40. Picking checkpoints by nominal lap time alone can select a brittle policy.

## Caveats

- **Objective.** RL optimizes lap time only. The teammates' mission also includes energy, and the 2200 mAh designs may win there. Energy per lap was not compared.
- **Plant limits.** No battery sag or thrust-versus-voltage model, the same as the teammates' simulator. Results mean "in this simulator".
- **Under-training.** M1 runs were still improving at 200 M steps. The conditioned runs had flattened (last six evaluations within ±0.03 s) but weren't proven converged. Longer training could shrink the 7" gap somewhat, but it can't remove the 1.1 cm margin problem of ranks 19 and 20.
- **Seeds.** Two seeds each for the conditioned policy and the fine-tunes. MuJoCo verification covers the first 5 held-out scenarios plus nominal: 7 designs for the conditioned policy and 3 designs for the fine-tunes.
- **Fine-tune selection.** The fine-tuned finalists were the notebook's defaults, not the RL top designs, so rank 8 (the RL best) wasn't fine-tuned.

## Slide-ready claims

1. A learned policy laps the fixed-hardware drone in **2.74 s vs 5.75 s** for the tuned controller (52% faster, after per-design fine-tuning), with **79/80 held-out laps**. MuJoCo confirms this: 12/12 laps, nominal times within 0.001 s of JAX.
2. **The controller changes which hardware wins.** The tuned controller's top design drops to 12th of 14 under RL (ρ = −0.24 between the rankings). The RL ranking follows thrust-to-weight (ρ = −0.996). Even after each design gets its own fine-tuned policy, the tuned controller's top two are 0.30 s slower than the baseline hardware.
3. **The fixed baseline hardware is already in the RL-optimal tied group.** The hardware search adds nothing measurable once the controller is good, on this lap-time-only objective.
4. **Aggressive control turns gate clearance into a hard constraint.** Below about 4 cm of margin per side, RL reliability collapses: 7" frames fail, and the tuned controller only gets them through by flying slowly.
