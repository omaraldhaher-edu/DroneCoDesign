# RL inner loop: work log

A running record of what was done and why, newest entries at the bottom. The plan is in [PLAN.md](PLAN.md).

## 2026-11-29 (Day 1)

### Branch setup

- Committed the previously uncommitted pure-JAX backend on **`sim-setup`** (commit `8cb61b8`). That covers `jax_quad.py`, `jax_control.py`, `bench_jax_vs_mjx.py`, `docs/jax_vs_mjx.md`, the benchmark JSON, and the README update. Nothing is pushed.
- Created **`rl-inner-loop`** from `origin/Outer-Loop-Optimization` and merged `sim-setup` into it.
  - **Decision:** base the work on the teammates' branch so the RL work can reuse their catalog, tracks, perturbation scenarios and archived baselines without copying them. Their branches stay untouched; `rl-inner-loop` is a new branch.
  - The README conflict was a single hunk. Kept their `### Setup` heading and added the JAX-backend paragraph above it.
- A read-only worktree of their branch also exists at `../DroneCoDesign-outer-loop`, used for running their tests. No commits there.

### D1.2: Cell export (`rl/export_cell.py` → `rl/data/cell_0.3kg_0.50m.json`, 104 KB)

- Exported the 20 feasible designs of the teammates' reliability cell: 0.3 kg payload, track `technical_gap_v1:0.5`. For each design: mass, inertia, max thrust, arm length, airframe clearance, the tuned plan and its nominal lap time and energy, and the full archived vehicle and mission for MuJoCo replay. Also exported the gate geometry, the i.i.d. perturbation bounds, their 40 exact held-out scenarios, and their held-out summary and selection.
  - **Decision:** a self-contained JSON means the Colab side needs only JAX and optax, with no `task2drone` or MuJoCo import.
- **Finding:** thrust-to-weight runs from 5.2 to 7.4 across the 20 designs, and it is unrelated to the tuned controller's ranking.
  - The highest-T/W design (nominal rank 20, T/W 7.44) has the *slowest* tuned lap, 9.10 s.
  - The two fastest tuned designs have T/W of only 5.5–5.6.
  - This is consistent with the motivation for the RL experiment: the tuned tracker isn't converting thrust margin into lap time.

### D1.3: Drag, wind and perturbations in the JAX plant

- **Measured, not guessed:** I probed MuJoCo's fluid forces on each exact vehicle MJCF from their `vehicle_mjcf` and fitted coefficients.
  - The drag is per-body-axis quadratic, `F_i = -c_i |v_i| v_i`, with zero fit residual.
  - The per-axis form fits the diagonal probe exactly. A `|v| v_i` form would be 57–71% off.
  - Example: c ≈ (0.0084, 0.0084, 0.0146) N/(m/s)² for the rank-1 design.
  - The linear and rotational fluid terms are about 1000× smaller, so they're dropped.
- Added three optional fields to `jax_quad.QuadParams`: `drag_body` (per-axis drag on airspeed), `wind` and `thrust_eff`. Their defaults are 0, 0 and 1, so existing code and the benchmark are unchanged. Also added `params_from_physical(...)`, which builds params from aggregate mass and inertia as their catalog defines them.
- Perturbations follow their `apply_scenario` semantics. Mass and inertia, thrust effectiveness (scales the wrench but not the command limit), motor lag, air density and wind change in the plant only; the controller keeps nominal parameters.
- **Validation (`rl/check_dynamics.py`):** the legacy controller flies the cell track on ranks 1, 7 and 20. JAX is compared against MuJoCo running through their exact `create_sim` + `apply_scenario` path.
  - Nominal: RMS 0.03–0.2 mm.
  - Held-out scenario 3003 (1.6 m/s wind, plus drag, lag and mass changes): RMS 0.04–0.26 mm.
  - Each stress factor alone (mass ×1.08, thrust ×0.85, lag ×1.5, drag ×1.5, wind 4 m/s): RMS ≤ 0.08 mm.
  - Combined stress diverges at t = 0.21 s. The overloaded drone sags to z ≈ 3 cm at takeoff and touches the floor in MuJoCo. That's a contact effect, not a dynamics mismatch; their scorer ignores floor contact before 2 s.
  - Drag ablation: with JAX drag off, the error is 89 mm RMS, so the drag term matters.

### D1.4: JAX racing environment (`rl/env.py`)

Decisions:

- **Timing.** The policy runs at 100 Hz. Under it, the rate controller and the semi-implicit Euler dynamics run at 2 ms substeps (×5). This is exactly what MuJoCo `QuadSim` does with `external_action`, which keeps the sim-to-sim check like for like.
- **Action.** Normalized `[-1, 1]^4` mapped to collective thrust from 0 to 4·fmax and body rates of ±(10, 10, 4) rad/s. These go to the existing `jax_control.rate_controller` and mixer with the *nominal* design. The plant uses the perturbed design, mirroring `apply_scenario`.
- **Scoring copies `GateRaceTracker`:**
  - a forward plane crossing inside the opening shrunk by the airframe radius (`arm + prop radius`) on both axes counts;
  - an in-opening crossing of a different gate fails the attempt (GATE_ORDER);
  - a lap is gates 0…5 then 0, timed from the first gate-0 crossing, with interpolated crossing times.
- **Collisions** are geometric, using a sphere of the same airframe radius against the gate bar ring, the posts, the ground (z < 3 cm after 0.3 s) and an out-of-bounds box. The aperture rule already treats the drone as that sphere, so the two rules are consistent.
  - **Note:** the shrunk opening at the 0.50 m gate is only ±6 cm for the rank-1 frame and ±1.1 cm for the 7-inch rank-20 frame. That is likely why the large frames are slow under the tuned controller, and it's a real precision test for RL.
- **Observations (43-D):** rotation matrix, body-frame velocity, body rates, altitude; for the next two gates, the body-frame relative position, gate normal and shrunk half-opening; the previous action; an 8-D normalized design descriptor (mass, T/W, inertia, arm, clearance, drag). The design descriptor stays in even for single-design runs, so the same network serves both.
- **Reward:** progress toward the target gate's centre, +5 per gate, −5 for a crash (which ends the episode), −0.005‖ω‖, and −0.01‖Δa‖². This follows the standard drone-racing PPO formulation (progress, gate bonus, crash, smoothness).
- **Resets:** 30% start from the standard start, on the pad at rest with identity attitude, the same state as MuJoCo. 70% start mid-track at a random phase, near the path, moving along it at 0–6 m/s, with the next gate as target. These are for exploration only; evaluation always uses the standard start. Each reset samples a design from the allowed set and, if randomization is on, an i.i.d. perturbation.
- **Check (`rl/smoke_env.py`):** the legacy autopilot, flown *through the RL action interface*, completes an ordered lap in 10.019 s against a 10 s reference, with its first gate at 4.30 s as in the MuJoCo demo, and no crash. CPU throughput is about 0.5 M policy steps/s (×5 physics).

### D1.5: PPO (`rl/ppo.py`, `rl/train.py`, `rl/evaluate.py`)

- PureJaxRL-style PPO: rollout, GAE and minibatch epochs all inside `jit`, with `lax.scan` over several updates per call.
  - Separate actor and critic tanh MLPs (256, 256), state-independent log-std, running observation normalization, clipped value loss, Adam with linear LR decay, gradient clipping at 0.5.
  - **Decision:** plain parameter dicts plus `optax` instead of flax. That means fewer Colab dependencies, and checkpoints are numpy pickles that the MuJoCo verifier can load on CPU.
- Defaults for the GPU: 4096 envs × 64 steps = 262k transitions per update, 4 epochs × 8 minibatches, γ = 0.99, λ = 0.95.
- `rl/train.py` writes `config.json`, `metrics.jsonl` (per chunk: return, gates per episode, crash breakdown, laps, mean lap time) and `ckpt_latest.pkl`. It runs a periodic deterministic nominal evaluation and keeps `ckpt_best.pkl` (most laps, then fastest). `--init` warm-starts from a checkpoint for fine-tuning.
- `rl/evaluate.py` runs deterministic flights from the standard start with the 35 s horizon from their `run_flight`, on nominal physics and with `--holdout` on their 40 exact held-out scenarios. Results are per design.

### D1.6: CPU smoke runs

- 3 M steps on the rank-7 design, with randomization: return rose from −9.5 to −3, gates per episode from 0.07 to 0.71, and the crash fraction fell from 1.0 to 0.83 in 1.2 min at about 45 k steps/s on CPU. The loop compiles and learns. The real budget, 150–200 M steps, is for the GPU.

### D1.7: Colab path

- `notebooks/colab_train.ipynb` is generated by `rl/make_notebook.py`. It mounts Drive, gets the code, installs optax, then has cells for M1 (nominal and randomized), the 4 extra seeds, the conditioned policy (2 seeds), finalist fine-tunes and learning curves. Every run writes to `MyDrive/drone_rl_runs/<run>`.
- Getting the code onto Colab:
  - **A:** `git clone` the `rl-inner-loop` branch. This needs the branch pushed, which is left for the user to approve.
  - **B:** upload `drone_rl_code.zip`, built by `bash rl/make_colab_zip.sh`: 21 files with only `rl/`, `sim/` and the cell JSON. **Tested:** unzipped into an empty directory outside the repo, it trains (single-design and conditioned) with no `task2drone` or MuJoCo present.

### D2.3, done early: MuJoCo sim-to-sim verifier (`rl/mujoco_verify.py`)

- Flies a checkpoint inside the teammates' *own* `create_sim` → `apply_scenario` → `run_flight`, which means MuJoCo contacts, their tracker, the energy limit and the 35 s deadline. It wraps `QuadSim.step` so the policy updates `external_action` every 5 substeps (10 ms). Plumbing tested on the smoke checkpoint: an untrained policy is scored as COLLISION, as expected.

### Fidelity benchmark after the `jax_quad` change

- Re-ran `bench_jax_vs_mjx.py fidelity`, as CLAUDE.md requires after any change to the dynamics. The numbers are identical to the documented ones: Euler 0.6 / 1.0 mm RMS, RK4 4.2 / 4.9 mm. The new optional terms change nothing when switched off.

### First real learning check: a stall at the narrow gate

- A 25 M-step CPU run on rank 7 with nominal physics (7.8 min, about 53 k steps/s):
  - return rose from −9.5 to +13, and the crash fraction fell from 0.96 to 0.25;
  - **but** the deterministic evaluation always stopped at 2 passes;
  - and the training timeout fraction rose to 0.75.
- **Diagnosis**, by tracing the deterministic flight:
  - The policy is very aggressive early: 18 m/s within 0.5 s, gates 0 and 1 passed by about 1.0 s.
  - It reaches gate 2 (the 0.50 m bottleneck) at 7 m/s, overshoots, loops back, then **hovers 0.5 m in front of it** with a (5, 10) cm offset, against a shrunk half-opening of ±8.2 cm for this frame.
  - This is a local optimum. Hovering costs 0 under a progress-only reward, while attempting the gate risks −5.
- **Fixes.** The evaluation task is unchanged: exact openings, standard start.
  1. A **time penalty** of −0.01 per step (−1/s), so stalling has a cost, and the **crash penalty raised to 10**, so crashing on purpose to stop the time penalty doesn't pay. Over a 12 s episode the maximum time cost is 12.
  2. **Opening randomization during training:** in 50% of episodes the narrowest gate is widened uniformly to 0.5–1.5 m. The policy observes each gate's shrunk half-opening, so it can tell. This gives it a gradient of difficulty instead of a cliff. The evaluation helper calls `reset(..., train=False)`, which always uses the true openings.
  3. **More practice at the hard gate:** 40% of mid-track starts are placed in the segment just before the narrow gate.
- All three are CLI flags (`--time-penalty`, `--wide-gate-frac`, `--hard-gate-start-frac`), so the ablation can be run on Colab if needed.
- Re-running the 25 M-step CPU check with the fixes (`rl/runs/cpu25m_nominal_v2`).

### v2 result: partial fix; the stall persists because of discounting

- 25 M CPU steps with the time penalty, opening randomization and hard-gate starts:
  - the collision fraction fell from 0.73 to 0.26;
  - but the timeout fraction rose to 0.73;
  - and the deterministic evaluation still ends at 2 passes.
- **Why:** with γ = 0.99 (a 1 s effective horizon), a time penalty of 0.01 per step adds up to only about −1 in discounted terms. That's far below the −10 crash penalty, so stalling is still the better bet until the policy can actually thread the opening.
- **v3 changes:**
  1. **Stall termination:** if no gate is passed for 3 s, the episode ends with the crash penalty (training only; evaluation keeps the 35 s run_flight horizon). Stalling is now never better than attempting. For reference, the slowest tuned design averages 1.5 s per gate.
  2. **Gate-axis shaping:** the progress term becomes potential-based. The potential is the distance to the gate centre plus, within 3 m in front of the gate, the distance from the gate's axis. Potential-based shaping doesn't change the optimal policy, but it rewards lining up on the axis early, which is what threading ±8 cm needs.
  3. **γ = 0.995** (a 2 s horizon), which better matches gate spacing at racing speed (about 0.5–1.5 s).
- New flags: `--stall-s`, `--axis-w`, `--gamma`. `smoke_env` still scores the autopilot lap at 10.019 s, so the evaluation path is unchanged.

### v3 result: laps emerge (25 M CPU steps, rank 7, nominal physics)

- Training: return went from −16.8 to +35.9 and gates per episode from 0.05 to 5.5, still rising steeply at the end. The stall fraction fell from a peak of 0.66 to about 0.2, and the policy now attempts and threads the narrow gate. The crash fraction is still high (about 0.65), so it's under-trained, as expected at 1/8 of the planned GPU budget.
- **Bug found and fixed:** the training lap metric counted partial circuits from mid-track starts, which produced an impossible mean lap of about 2.4 s.
  - The rule is now "the next gate-0 pass after the lap-start pass closes the lap". With ordered passes, gates 1–5 must lie in between.
  - Evaluation from the standard start was never affected, because its first pass is gate 0. The `smoke_env` autopilot lap is still 10.019 s.
- **Deterministic evaluation** of the last checkpoint:
  - JAX: nominal fails with a collision after 2 gates. Held-out: **2/40 laps, median 3.198 s**.
  - MuJoCo (`rl/mujoco_verify.py`, their `run_flight` scorer), nominal plus held-out 3001–3005: the same failure mode (collision after gates [0, 1]) in 5 of 6 cases, and **held-out 3004 completes the ordered lap in 3.195 s**.
- **First evidence for the RL hypothesis.** On the same rank-7 hardware the tuned controller laps in 5.754 s nominal; its retimed reliable pace is 6.85 s target with 33/40 held-out. A learned policy has already shown complete laps around 3.2 s, about 44% faster, but it isn't reliable yet. The question for Day 2 is whether it becomes reliable at GPU scale.
- **Sim-to-sim note:** JAX and MuJoCo agree on outcomes in 5/6 flights. The disagreement went in the expected direction: JAX's spherical airframe collision check is stricter than MuJoCo's flat-drone geometry. So JAX success rates are, if anything, conservative.

### End of Day 1: status against the plan

D1.1–D1.7 are done, and D2.3 (the MuJoCo verifier) and the Day 3 comparison script (`rl/compare.py`) were done early. **Day 2 starts on Colab** with the notebook cells, in order: M1 nominal, M1 randomized, the seed sweep, then the conditioned policy.

Expected outcome: the CPU curve was still rising steeply at 25 M steps, and the GPU runs are 150–200 M steps.

If M1 doesn't reach reliable laps by mid-Day 2, the next levers are:

- a larger `--total-steps`;
- `--axis-w 2`;
- `--wide-gate-frac 0.7`;
- a larger network (`--hidden 512,512`).

## 2026-11-29 (evening): code pushed for Colab

- With the user's approval, pushed `rl-inner-loop` to GitHub. The repo is public, so Colab clones it without a token. The notebook now clones by default and runs `git pull` when re-run. The zip route remains as option B.
- Added [COLAB.md](COLAB.md) with short setup and run instructions.

## 2026-11-30: Colab results back, Day 2 and Day 3 analysis

- **Runs returned** (copied to `rl/runs/drone_rl_runs/`; the JSON is archived in `results/run_data/`):
  - `m1_nominal_s0`;
  - `m1_dr_s0..4`;
  - `cond_dr_s0`, `cond_dr_s1`;
  - `ft_r1_s0`.
- **Throughput.** The T4 ran at about 540 k env-steps/s, so 200 M steps took 7 min and 600 M took 19 min. That is about 10× faster than budgeted, so compute was not the constraint.
- **D2.1 M1: go.**
  - All 5 randomized seeds are reliable on held-out: 198/200 flights complete.
  - Nominal lap times are 3.37–9.91 s. Every run was still improving when it stopped, so this spread reflects how far each run had converged and is not a noise floor.
  - The nominal-only run never lapped. The narrow-gate widening applies only with randomized training, and that curriculum turned out to matter.
- **D2.2 noise floor: decision.** The M1 seed spread is unusable because those runs hadn't converged. Instead, I took the noise floor from the conditioned policy's two seeds:
  - the seeds agree on rank (ρ = 0.947);
  - seed 1 has a common offset of −0.12 s;
  - after removing that offset, the paired standard deviation is 0.055 s, which gives a per-seed noise floor of about 0.04 s;
  - a tie is a gap under 0.08 s.
- **D3.1 conditioned evaluation:**
  - 12 of the 5"/6" designs complete 79–80/80 held-out laps at 2.90–3.13 s.
  - 7" frames are unreliable (0–46%). Their gate margin is 1–4 cm per side, versus 6–8 cm for the 5"/6" frames.
- **D3.4 comparison (`rl/compare.py --noise-floor-s 0.04`):**
  - Spearman ρ between the tuned and RL rankings is −0.24.
  - ρ between thrust-to-weight and lap time is −0.996 for RL, against +0.30 for the tuned controller.
  - The RL best is an 8-way tie that includes the fixed baseline (rank 7).
  - The tuned controller's ranks 1 and 2 are 0.19–0.24 s behind under RL.
- **D3.3 MuJoCo (`cond_dr_s1`, 7 designs × 6 scenarios):**
  - 41/42 laps complete.
  - Nominal lap times are within 0.08 s of JAX, with the same ordering.
- **D3.2 fine-tunes:**
  - Only `ft_r1_s0` ran: rank 1 went from 3.18 s to 3.06 s nominal, still behind the RL best.
  - The other fine-tunes were cut, per the plan's cut list.
- **D3.5:**
  - Wrote [RESULTS.md](RESULTS.md).
  - Made the figure `results/rl_vs_tuned.png`, generated by a script in the session scratchpad that reads `results/comparison.json`.

## 2026-11-30 (later): all fine-tunes back

- **Runs.** All 8 fine-tunes returned: ranks 1, 2, 7 and 20 (the notebook defaults), 2 seeds each, warm-started from `cond_dr_s0`, with held-out evaluation. RESULTS.md replaces the earlier "partial" entry with a table.
- **Rank 7.** It went from 2.98 to 2.75 / 2.73 s (40/40 and 39/40 held-out).
- **Ranks 1 and 2.** They went from 3.18 / 3.14 to about 3.05 s. The gap to the baseline grew from about 0.2 s to 0.30 s.
- **Rank 20.** It never passes the narrow gate (0/80), which confirms the gate margin is a geometric limit, not under-training.
- **MuJoCo.** I flew 5 fine-tunes in MuJoCo: 30/30 laps, with nominal times within 0.012 s of JAX.
- **Reliability discrepancy.** `ft_r1_s1` completes 26/40 held-out laps in JAX but 6/6 in MuJoCo, consistent with JAX's stricter collision check. Its best checkpoint was chosen on one nominal lap. Selecting checkpoints by held-out results would be more robust if more runs are done.
- **Tooling gotcha.** `wsl.exe` expands `$VAR` before `bash -lc` sees it. Shell variables inside the WSL command silently become empty, which is why the first batched verify failed. Expand them on the Windows side, or write literal paths.

## 2026-11-30: race demo video

- Added `rl/render_race.py`. It flies the same design with the tuned controller (`create_sim` with its tuned `FlightPlan`) and with an RL checkpoint (through `mujoco_verify.fly`, which gained an `on_sim` hook), both in the teammates' MuJoCo evaluator.
- It records full `qpos` every 10 ms, then replays both drones in one scene using `mjv_addGeoms`.
- Layout: an overview camera on top and a chase camera per drone below, with lap timers.
- Colours: tuned is white and RL is blue, because the gates are already orange.
- Rank 7 with `ft_r7_s0`: the tuned lap is 5.754 s and the RL lap is 2.753 s, matching the scored results.
- **Alignment decision.** The default video aligns the two lap clocks at gate 0. At a standing start, the tuned controller's takeoff ramp reaches gate 0 at 3.89 s, against 0.74 s for RL. That gap would mix takeoff time into a lap comparison. `--align start` keeps the raw takeoff race.
- Outputs: `sim/videos/race_r7.mp4` (7.5 s) and `race_r7_from_takeoff.mp4` (10.6 s). Copies are committed in `docs/rl_inner_loop/media/` (`sim/videos/` itself is gitignored); the still frame is in `results/race_r7.png`.

## 2026-12-02: full co-design loop (outer optimizer + RL inner loop)

**Goal (user).** Have results for a presentation today and the report by Friday. The optimizer should change a design vector and use the RL inner loop, with lap time, energy and cost fed back to it. A few trained examples are fine if compute is the limit.

**Design vector** (`rl/design_space.py`): x = (arm length, prop diameter, motor max thrust per unit, battery Wh).
- It's a continuous relaxation of the teammates' bench catalog:
  - frame mass and cost are linear in arm length;
  - motor-unit mass and cost are linear in thrust;
  - max power follows momentum theory, P = k F^1.5 / D, with one fitted k;
  - battery mass, cost and max current are linear in Wh.
- The vehicle is assembled with the same rules as `task2drone.catalog.build_vehicle`: avionics, payload, the same simple inertia model, and clearance = arm + prop radius.
- Drag is regressed on (arm, prop, mass) from the 20 MuJoCo-fitted catalog vehicles.
- Fit against the 20 catalog vehicles:
  - mass, inertia and cost within 1.5%;
  - thrust and clearance exact;
  - drag within 6.6%;
  - max power within 10%.
- Constraints:
  - the teammates' static constraints (cost ≤ $300, mass ≤ 1.5 kg, thrust-to-weight ≥ 2, supply power ≤ V × I_max, which couples motor size to battery current);
  - rotor overlap (prop ≤ √2 × arm);
  - the drone fits through the 0.50 m gate.

**Inner loop.** One design-conditioned PPO policy.
- **Fallback, available now:** `cond_dr_s1`, trained on the 20 catalog designs. It generalizes to the continuous designs the optimizer picks; they complete all 41 held-out flights, with MuJoCo agreeing.
- **Main:** `cont_s0`, trained on Colab over 2048 sampled feasible continuous designs, warm-started from `cond_dr_s1` (`--cell rl/data/cell_continuous.json`). Local CPU training would take over 3 h at 51 k steps/s, so it runs on Colab.

**Feedback per candidate** (`rl/codesign.py`), from 33 flights (nominal plus 32 random i.i.d. scenarios, kept separate from the 40 held-out ones):
- median lap time;
- median electrical energy per lap, using the teammates' power model `avionics + P_max · mean(frac^1.5)` integrated over the lap;
- parts cost;
- reliability (the fraction of flights that complete a lap).

**Objective.** J = lap/lap_ref + w_E · energy/energy_ref + w_C · cost/cost_ref, plus penalties for:
- constraint violations;
- reliability under 95%;
- a battery that can't last the race (`--race-laps`, with the mission's 10% energy reserve).

The references are the fixed baseline flown by the same policy, so the baseline scores J = 1 + w_E + w_C. Four weightings: speed (0, 0), balanced (0.5, 0.5), budget (0, 2), efficiency (2, 0).

**Optimizer.** CMA-ES (pycma) on the normalized box: population 16, 25 generations, 400 evaluations per setting. Random search with the same budget is the sanity check the roadmap asks for in Phase 4.
- A candidate evaluation is very cheap: about 650 candidates × 33 flights in 38 s on CPU, so compute is not the limit for the outer loop.
- The finalists are re-scored on the teammates' 40 held-out scenarios (35 s horizon) and flown in MuJoCo through their `create_sim` / `run_flight` (`rl/codesign_report.py`).

**Energy-model note.** For catalog parts, the teammates' MuJoCo scorer uses the measured bench power curves; for anything else it uses the generic formula. With the same bench model, RL on the baseline uses 1.42 Wh per lap (MuJoCo, `ft_r7_s0`), against 0.81 Wh for the tuned controller: 1.75× the energy for a lap 2.1× faster. The generic formula reads about 10% higher on the baseline, so energy comparisons inside the optimizer are relative. Continuous designs are given `model_version="synthetic-fixture-v1"`, so MuJoCo scores them with the same formula as JAX.

**Tooling.** Shell loops through `wsl.exe` use a script file (`rl/runs/run_codesign.sh`) because of the `$VAR` expansion gotcha.

### Co-design results with the catalog policy, and a generalization check

- **Runs.** Eight optimizations: 4 objective settings × 10- and 20-lap races. All 8 winners were flown in MuJoCo (nominal plus 3 held-out scenarios): 31/32 flights complete, with lap times within 0.04 s of JAX. Summary in [CODESIGN.md](CODESIGN.md).
- **Optimizer quality.** CMA-ES beats random search on the same budget, and the best catalog design, in all 8 cases.
- **10-lap race, against the baseline flown by the same policy:**
  - speed optimum: −2.7% lap time;
  - balanced: −25% energy and −11% cost, for +3.3% lap time;
  - efficiency: −28% energy.
- **20-lap race.** The baseline fails the race requirement. The optimizer picks an in-between battery (38.6 Wh) and is 5.4% faster than the best catalog design.
- **Generalization check (`rl/generalization.py`).** 64 fresh designs, each with at least 3 cm of gate margin per side, all unseen in training:
  - the catalog policy is reliable on only 24/64, 6 never lap, and mean held-out success is 0.67;
  - failures correlate with a small gate margin (r = 0.66), a long arm and a lower thrust-to-weight.
- **Decision.** The optimizer is biased toward designs the policy happens to fly well. So these results are reported as preliminary, and the continuous-design policy is trained longer (1e9 steps, plus an optional second seed) before final numbers.

### Continuous-design policies back (`cont_s0`, `cont_s1`): final co-design results for Dec 2

- **Training.** 1e9 steps each, warm-started from `cond_dr_s1`. Each took 12.9 min on Colab at about 1.4 M steps/s, a faster GPU than the T4. Nominal success on the 64 evaluation designs rose from about 30/64 to 49/64 (seed 0) and 58/64 (seed 1) during training.
- **Generalization on the 64 unseen designs** (`codesign/generalization.png`):

  | Policy | Reliable designs | Mean held-out success |
  |---|---:|---:|
  | `cond_dr_s1` | 24/64 | 0.67 |
  | `cont_s0` | 45/64 | 0.90 |
  | `cont_s1` | 55/64 | 0.97 |

  The continuous policies never fail to lap any of the 64.
- **Co-design** (16 optimizations: 2 policies × 2 race lengths × 4 settings):
  - CMA-ES beats the best catalog design 16/16 times and random search 15/16;
  - all winners fly their MuJoCo flights 4/4, within 0.02 s of JAX.
- **Main results (`cont_s1`, 10 laps):**
  - speed: −6.8% lap time;
  - efficiency: −48% energy;
  - budget: −19% cost.
- **20 laps:** the speed optimum is 8.7% faster than the best catalog design. Efficient designs need about 20 Wh, fast ones about 45 Wh.
- **Finding.** The better inner loop more than doubled the co-design gains over the catalog-trained policy (−2.7% → −6.8% lap time, −28% → −48% energy). The optimizer had been avoiding designs the old policy couldn't fly. CODESIGN.md was rewritten around these results; the catalog-policy run is kept as the comparison.
- **Optimum at the bounds.** Several optima sit at the design-box limits (motor 11 or 22 N, battery 15 Wh). This is noted as a caveat rather than widening the box, because the limits come from the catalog's part range.
- **Figures.** Fixed the trade-off colour bar (it showed negative Wh) and added `--figures-only` to redraw from `results.json`.
- **Generalization result.** `cond_dr_s1`'s figures were regenerated. The generalization JSON in `codesign/` now holds all three policies; the earlier catalog-only file is in `rl/runs/` and not tracked.

### Longer and larger policies (`cont_long`, `cont_big`): new main policy

- **Training** (Colab L4, 2048-design continuous cell, 3e9 steps each):
  - `cont_long`: 256×256, warm-started from `cond_dr_s1`, seed 2, 38 min at 1.39 M steps/s;
  - `cont_big`: 512×512, from scratch, lr 3e-4, seed 3, 78 min at 0.66 M steps/s.
  - In-training evaluation: 60/64 and 62/64 designs lap; mean lap 2.88 s and 2.66 s.
- **Generalization on the 64 unseen designs** (`codesign/generalization.png`, now with five policies):

  | Policy | Reliable designs | Mean held-out success | Median lap |
  |---|---:|---:|---:|
  | `cont_s1` (1e9) | 55/64 | 0.968 | 2.897 s |
  | `cont_long` (3e9) | 63/64 | 0.995 | 2.877 s |
  | `cont_big` (512×512, 3e9) | 63/64 | 0.994 | 2.625 s |

- **Paired by design:**
  - `cont_big` is faster than `cont_long` on all 64 designs (median −8.4%) and faster than `cont_s1` on all 64 (−9.2%);
  - `cont_long` is about 1% faster than `cont_s1`.
  - So longer training bought reliability, and network capacity bought speed.
- **Co-design** (16 more optimizations, plus held-out and MuJoCo checks):
  - **`cont_big`, 10 laps:** speed −9.8% lap time, efficiency −53% energy, budget −19% cost;
  - **`cont_big`, 20 laps:** the speed optimum is 10.2% faster than the best catalog design, with a 54 Wh battery; efficient designs use 19–22 Wh;
  - **`cont_long`:** speed −9.7%, efficiency −56%, budget −19%; 20 laps −6.8%.
- **Combined gain.** The baseline drone under `cont_s1` laps in 2.829 s. The `cont_big` speed optimum laps in 2.232 s, 21% faster: better training plus co-design together.
- **Optimizer quality.** Over all 32 runs with continuous policies, CMA-ES beats the best catalog design 32/32 times and random search 31/32. Every MuJoCo flight was 4/4, within 0.04 s of the JAX held-out median.
- **Decision.** `cont_big` becomes the main policy in CODESIGN.md, which was restructured with a cross-policy table.
  - **Robust across all four continuous policies:** the speed optimum maxes out motor thrust; the efficiency optimum is the largest prop on the smallest motor; the budget optimum is the smallest frame, about $171.
  - **Policy-dependent:** the speed optimum's arm and prop.
- **New caveat.** A few optima pass 95% reliability on the optimizer's 33 scenarios but reach only 37–38/41 held-out. Fix for the report: more scenarios in the optimizer, or re-screening the top candidates.

### Design renders for the presentation

- **`rl/render_designs.py`** renders the fixed baseline and each CMA-ES optimum from a result folder, with the same camera and scale. Output: `codesign/renders/` (`cont_big_laps10` finalists).
- **What's true to scale:** arm length and prop diameter come from the simulator's own MJCF builder.
- **What's illustrative only:** motor radius scales with √(max thrust), and a battery box scales its volume with Wh (baseline = 1300 mAh 6S). Neither changes the dynamics.
- **Presentation deck.** Restructured around the problem (a co-design environment scoped to one racing track) and the move from a tuned controller to an RL pilot. Changes:
  - dropped the budget goal and the training details;
  - added a slide with the design renders.

### Is the speed optimum just "lighter and more thrust"? (Dec 3)

- **Question.** A reviewer could argue the speed optimization reduces to "lower mass, higher thrust = faster".
- **Test.** Two new optimizer options, applied to the speed goal (10 laps, `cont_big`):
  - `--fix motor_thrust_n=15.3736` holds the baseline motor;
  - `--fix-tw baseline` solves motor thrust so every design has the baseline thrust-to-weight (6.66).
- **Fixed motor:** the optimum laps in 2.346 s held-out, 5.2% faster than the baseline (2.474 s). It gets there by shedding mass: shortest arm (0.095 m) and a 20 Wh battery, which raises thrust-to-weight to 7.25. So still mostly mass.
- **Fixed thrust-to-weight:** the optimum laps in 2.438 s, only 1.5% faster, and CMA-ES barely beats random search (J 0.985 vs 0.987). The best catalog design (thrust-to-weight 6.83) is faster still.
- **Across all 2,962 reliable designs flown** in the `cont_big` searches, a smooth function of thrust-to-weight explains R² = 0.993 of lap time (residual sd 16 ms vs 200 ms total). Adding arm, prop and battery raises it only to 0.997.
- **Conclusion.** In the 4-D space, the criticism is correct for the speed goal: speed is a thrust-to-weight problem, and the geometry variables barely move lap time.
  - Geometry does matter for the **energy** goal: the efficiency optimum is the largest prop on the smallest motor, from momentum theory.
  - It also matters for the **20-lap** battery coupling.
- **Next.** The arm angle is added to give speed a geometric trade-off. It changes the roll/pitch inertia split and, with the attitude-aware gate check, how the frame fits through gates.

### Arm-angle design space (overnight Colab run)

- **Design vector:** x = (arm, angle 30–60°, prop, motor thrust, battery).
  - The motors sit at ±angle from the body x axis: 45° is the symmetric X, smaller is long and narrow, larger is wide.
  - Roll inertia comes from the lateral motor offset, pitch inertia from the longitudinal one.
  - Rotor overlap uses the closer pair of neighbouring motors.
  - The static gate-fit constraint uses the nose-first half-width.
- **Gate rule (`Config.oriented_gates`).** Aperture and frame-ring checks use the airframe footprint rotated by the current attitude: four prop discs (projected radius) plus the core box.
  - A narrow frame can pass a gate nose-first that it would hit sideways.
  - Unit test at the 0.50 m gate, 8 cm off centre:
    - the 30° frame passes nose-first and collides sideways;
    - the 60° frame does the reverse;
    - the 45° frame passes both ways.
- **MuJoCo validation.** `mujoco_verify` wraps the teammates' evaluator at runtime: motors at the angle, and the same oriented aperture rule. Contacts stay MuJoCo's own. The teammates' code is unchanged.
- **Policy.** The observation gains pitch inertia, angle, half-width and half-length, so the policy is trained from scratch. Notebook cells `angle_big` (512×512, 5e9 steps, seed 4) and optional `angle_big_s1`.
- **Data.** `rl/data/cell_angle.json`: 2048 feasible designs over the full angle range, thinning near 30° and 60° where props would overlap. The 4-D code path is unchanged (baseline still 2.512 s; design-model fit errors identical).

### Arm-angle results (Dec 4)

- **Training (Colab, L4).** `angle_big` (seed 4) and `angle_big_s1` (seed 5): 512×512, 5e9 steps, oriented gates. Final in-training eval: 55/64 and 59/64 designs lapping, mean lap about 2.65 s. Configs and metrics are in `results/run_data/angle_big*`.
- **Generalization (64 unseen 5-D designs, 41 scenarios each).**
  - `angle_big_s1`: 60/64 reliable;
  - `angle_big`: 35/64.
  - Median lap is about 2.65 s for both. The seed gap is large; `cont_big` reached 63/64 in the easier 4-D task.
- **Co-design.** Both policies, 10 and 20 laps, speed, balanced and efficiency goals: `codesign/angle_big*_laps{10,20}`.
  - Same pattern as 4-D: speed −8% and −9%, efficiency −48% and −54% energy (10 laps).
  - CMA-ES beat random search in 18/18 angle-space searches.
  - Every optimum flew 4/4 in MuJoCo through the angled-frame adapter.
- **Does the angle break the thrust-to-weight story? No.**
  - With T/W fixed at the baseline, the free-angle optimum (2.464 and 2.456 s) is no faster than the 45°-fixed optimum (2.460 and 2.469 s). Both are only about 1% faster than the baseline.
  - The chosen angle swings between 38° and 49° from one policy to the other, so the objective is flat in the angle.
  - Without the T/W constraint, angle fixed at 45° (2.261 and 2.248 s) is at least as good as angle free (2.293 and 2.258 s). The extra dimension only dilutes the 400-evaluation budget.
  - All 12 unconstrained optima sit at 41–47°.
  - R² of lap time on a T/W polynomial, over 3,632 reliable angle-space designs: 0.990. Adding all geometry gives 0.994, and adding (angle−45)² changes nothing. The 4-D figure is 0.992 (3,032 designs). Script: `rl/runs/r2_angle.py` (gitignored), over `cmaes_history` evals.
- **Decision.** Report it as a finding: on this track the speed goal is a thrust-to-weight problem, and geometry matters through the energy and battery trade-offs. Written up in CODESIGN.md, "Is the speed optimum just lighter and more thrust?".
  - Making geometry matter for speed would need sim effects we don't model: tighter gates or turns, prop-wash or rotor interference, voltage sag.
