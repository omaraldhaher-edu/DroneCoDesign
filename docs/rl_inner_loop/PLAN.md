# RL inner loop: 3-day plan (Nov 29 – Dec 1, 2026)

Branch: `rl-inner-loop`. It starts from `Outer-Loop-Optimization` and merges `sim-setup` (the pure-JAX dynamics). The teammates' branches are not modified.
Running log of work and decisions: [WORKLOG.md](WORKLOG.md). **Results: [RESULTS.md](RESULTS.md).** Colab setup and running: [COLAB.md](COLAB.md).

## Question

**Does the hardware ranking change when the controller is a learned policy that can use the hardware's limits?** The comparison is against the teammates' 32-rollout tuned cascaded controller.

Both outcomes are worth reporting:

- If the ranking changes, controller capability changes which hardware wins, and co-design needs a learned inner loop.
- If the ranking is stable, a cheap tuner is enough for hardware selection, and RL only buys lap time.

## Scope (fixed so it fits in 3 days)

**Task.** The teammates' reliability cell: 0.3 kg payload, 0.50 m bottleneck gate, track `technical_gap_v1:0.5`. That is a 6 × 3 m figure-eight with six gates. Gate 2 is 0.50 m wide; the others are 1.5 m.

**Lap rule.** A lap is gates 0…5 then 0 again, in order, through the opening shrunk by the airframe radius, as in `GateRaceTracker`.

**Designs.** The 20 feasible catalog designs in that cell, with the mass, inertia and max thrust taken from their archived requests (`results/reliable_hardware_v1/plans.json`).

**Baselines** (already computed by the teammates, nothing to rerun):

- each design's nominal tuned lap time;
- 40-scenario held-out results for the 13 finalists;
- the fixed-hardware baseline: 1900KV/DAL5046, 1300 mAh, 105 mm.

**Perturbations.** The same i.i.d. bounds as their `validation.py`:

| Quantity | Range |
|---|---|
| Mass (and inertia) | ×0.95–1.05 |
| Thrust | ×0.90–1.05 |
| Motor lag | ×0.80–1.25 |
| Drag | ×0.70–1.30 |
| Wind (x and y) | ±2 m/s |

Held-out evaluation uses their exact 40 scenarios (seeds 3001–3040).

**Policy interface**, as in the project plan:

- Observations: body-frame velocity, attitude, body rates, the relative pose of the next two gates, the previous action and the design vector.
- Actions: collective thrust and body rates, passed to the existing rate controller and mixer, ported to JAX.

## Where things run

| Work | Where | Why |
|---|---|---|
| Env/PPO code, unit checks, tiny CPU smoke runs (`JAX_PLATFORMS=cpu`) | Laptop (WSL) | Fast iteration; no GPU needed |
| PPO training: fixed design, seed sweep, design-conditioned policy, fine-tunes | **Google Colab GPU** | All GPU-heavy work |
| MuJoCo sim-to-sim check of trained policies (CPU `QuadSim`, real contacts) | Laptop (WSL) | CPU-only; it is the teammates' referee simulator |
| Figures and write-up | Laptop | — |

**Colab workflow.** The notebook `notebooks/colab_train.ipynb` does the following:

1. Clones the `rl-inner-loop` branch. This needs the branch pushed to GitHub. The fallback is uploading a zip of the repo to Drive.
2. Installs `optax`. Colab already ships JAX with CUDA.
3. Trains with checkpoints written to Google Drive every few minutes, so a disconnect loses little work.
4. Writes metrics as JSON next to the checkpoints.

Each run is meant to take under about 1 hour, to stay inside Colab session limits. The pulled-back JSON and checkpoints go in `rl/runs/` (gitignored) for local evaluation.

## Schedule

### Day 1: Sat Nov 29 (local; code, no heavy GPU)

- [x] D1.1 Create branch `rl-inner-loop`; merge the JAX backend; resolve the README conflict.
- [x] D1.2 Export the 20 cell designs and the tuned-controller baselines to `rl/data/cell_0.3kg_0.50m.json`.
- [x] D1.3 Add body-frame drag and wind to `jax_quad.py`, with coefficients fitted to MuJoCo's fluid model for each vehicle. Re-check JAX vs MuJoCo fidelity with drag on.
- [x] D1.4 JAX racing env: track, ordered gate passes with aperture check, gate-frame and ground collisions, reward, observations, domain randomization, auto-reset.
- [x] D1.5 PPO in JAX (optax), optionally conditioned on the design.
- [x] D1.6 CPU smoke run: the reward curve rises and the drone learns to take off and reach gate 0. Compile and step-rate sanity checks.
- [x] D1.7 Colab notebook, plus instructions to push the branch (the push needs the user's approval).

### Day 2: Sun Nov 30 (Colab)

- [x] D2.1 **M1.** PPO on the fixed-baseline design, first nominal then with domain randomization.
  - Go: at least 95% lap completion on nominal physics by midday.
  - Fallback: simplify the reward or the observations. If it still fails, report the tuned-controller story and RL as negative or partial.
- [x] D2.2 **Noise floor.** 3–5 seeds on the same design; report the lap-time standard deviation and completion rate.
- [x] D2.3 **Sim-to-sim check (local).** Fly the policy in MuJoCo `QuadSim` through `external_action`, using the teammates' scoring (contacts, gate order).
- [x] D2.4 Start the design-conditioned policy over all 20 designs on Colab, overnight if needed.

### Day 3: Mon Dec 1

- [x] D3.1 Evaluate the conditioned policy per design: nominal, and on the 40 held-out scenarios, in JAX.
- [~] D3.2 (partial: 1 of 8 runs; cut per cut list) Short per-design fine-tunes for the top 3–4 designs, 2 seeds each (Colab).
- [x] D3.3 MuJoCo verification of the finalists (local).
- [x] D3.4 Comparison: Spearman rank correlation between the RL and tuned hardware rankings; lap time and completion against the tuned and retimed results; the fixed-hardware baseline flown by the same policy. Hardware gaps smaller than the D2.2 noise floor are reported as ties.
- [x] D3.5 Figures and results doc (`docs/rl_inner_loop/RESULTS.md`), plus slide-ready claims.

### Cut list if behind (in this order)

1. D3.2 fine-tunes.
2. Run D3.3 on the baseline design only.
3. Narrow-gap or extra cells; these are not planned anyway.

### Not in scope

Plugging an `RLTaskEvaluator` into `task2drone`'s outer search (the adapter seam exists; it's future work), new tasks, sensors, and calibration.

## Known risks

- **Simulator exploitation.** RL flies at the limits, so drag must be on (D1.3). There is still no battery sag or thrust-versus-voltage model, so results mean "in this simulator", as with the teammates' results.
- **JAX vs MuJoCo collision mismatch.** JAX uses geometric checks: a sphere of airframe radius against the gate bars and the ground. D2.3 and D3.3 measure the transfer to MuJoCo.
- **Noise.** If the noise floor is larger than the hardware gaps (median 4.8% in the teammates' data), the honest result is "tied under RL".
