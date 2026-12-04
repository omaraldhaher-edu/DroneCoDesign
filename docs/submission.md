# Reproducing the final presentation

Use the root of a clone of `main` for every command. The [as-presented deck](../presentation/As-presented.pdf) is the reporting reference. Outputs below go in the ignored `runs/` directory. Use a new output directory for a second sweep.

## First five minutes

1. Run `python3 scripts/check_presentation.py` to reconstruct and check the displayed results from committed data. The script exits with an error for a mismatch.
2. Watch the [RL vs tuned-controller race](../docs/rl_inner_loop/media/race_r7.mp4) and open the [four-way shaft video](../results/presentation_caves/Vertical%20Shaft.mp4).
3. Install the simulator, check the archived sweep and fly the winning 300 g drone again:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[sim,reports,dev]'
python -m task2drone.evidence results/joint_tuning_v1 --verify
python -m task2drone.replay results/joint_tuning_v1/winners/payload_0.3_gap_0.5/best_flight.json --check
python -m pytest -q
```

The evidence check covers 25 conditions, 675 candidate trials and 6,048 simulated tuning rollouts. The replay runs physics with the saved plan. Expect **4.066 s** and **1.442 Wh**. On Windows, activate the virtual environment with `.venv\Scripts\activate`. Commands below use a POSIX shell.

## Slides 2–5 — catalog hardware and a tuned pilot

The exhaustive outer loop tries three matched motor/propeller pairs, three batteries and three frames. In the payload/opening sweep, each eligible build receives the same budget of 32 controller and trajectory proposals. The 16 feasible conditions form the denominator for the 4.82% median hardware gain. Nine cells fail the build or mission constraints. In the budget experiment the controller gains are fixed and every eligible build tries the same 16 paces. These are distinct experiments. The CMA-ES procedure introduced on slide 3 applies to the continuous RL racing study on slides 7–9.

```sh
python -m task2drone.payload_gap --inner-mode joint --inner-rollouts 32 \
  --payloads-kg 0 .3 .6 .8 1 --gaps-m .30 .35 .43 .50 .70 \
  --workers 4 --plots --output runs/joint_sweep
python -m task2drone.bench_pace_grid --output runs/budget_sweep --workers 4
python scripts/check_presentation.py --budget-dir runs/budget_sweep
```

Compare the fresh sweep to the [archived cell table](../results/joint_tuning_v1/cells.csv) and the [budget winners](../results/bench_pace_grid_v1/winners.csv). The open-course caps were $210 and $240, while the selected builds actually cost $208.95 and $221.95. Full protocols and near-ties are in the [joint tuning report](joint_tuning_experiments.md) and [four-course comparison](proposal_evaluation_summary.md).

## Slides 6–9 — learned pilot and continuous hardware search

The racing pilot observes flight state, upcoming gates and hardware features, and commands collective thrust and body rates. PPO rewards progress and gate crossings and penalizes crashes. The pilot is trained across hardware before candidate evaluation. CMA-ES varies arm length, prop diameter, maximum motor thrust, and battery capacity. Its score combines baseline-normalized lap time, weighted energy and cost, with feasibility, reliability and endurance penalties. Each feasible candidate gets one nominal plus 32 randomized flights. Finalists are evaluated separately on one nominal plus 40 held-out flights. The score uses median time and energy of successful laps. The speed and efficiency winners each completed 38 of 41 held-out flights; the balanced winner completed all 41.

| Displayed result | Source and interpretation |
|---|---|
| 2.75 s vs 5.75 s | [Rank-7 race and specialist policy](rl_inner_loop/RESULTS.md). This demonstration used the rank-7 fine-tuned policy. |
| 24 vs 63 of 64 reliable | [Per-design evaluations](rl_inner_loop/codesign/generalization.json). Reliability requires at least 95% success on a design. The larger network was faster on all 64 than the equal-training-length smaller network, with an 8.4% median paired reduction. The 9.2% comparison used the shorter-trained continuous policy. |
| 2.47, 2.23, 2.54 and 2.82 s | Baseline, speed, balanced and efficiency builds using the shared `cont_big` policy. See [10-lap finalists](rl_inner_loop/codesign/cont_big_laps10/finalists.json), [search history](rl_inner_loop/codesign/cont_big_laps10/results.json), [design images](rl_inner_loop/codesign/renders) and [training config](rl_inner_loop/results/run_data/cont_big/config.json). |

To test the racing environment on CPU and regenerate the published convergence, trade-off and design figures from search records:

```sh
python -m pip install -e '.[rl]'
python -m rl.smoke_env
mkdir -p runs/racing_figures
cp docs/rl_inner_loop/codesign/cont_big_laps10/results.json runs/racing_figures/
python -m rl.codesign_report runs/racing_figures --figures-only
# Recreate the slide 9 renderings on a machine with OpenGL.
python -m rl.render_designs docs/rl_inner_loop/codesign/cont_big_laps10 --out runs/racing_designs
```

**Training and live RL evaluation.** The Git submission contains the configs, training curves, evaluation records and videos. The original binary checkpoints were saved to Google Drive during training. To produce a new shared policy, use the [Colab notebook](https://colab.research.google.com/github/omaraldhaher-edu/DroneCoDesign/blob/main/notebooks/colab_train.ipynb), or run the command below on a machine with GPU-enabled JAX. The published `cont_big` run started from scratch, seed 3, on an NVIDIA L4 with JAX 0.11.1. Randomized training and software differences can affect the resulting policy. Training took about 78 minutes on the team's L4. A CPU smoke run exercises the environment but does not recreate the trained policy.

```sh
python -m rl.train --cell rl/data/cell_continuous.json --designs all --hidden 512,512 \
  --total-steps 3e9 --eval-designs 64 --seed 3 --out runs/policies/cont_big
python -m rl.codesign runs/policies/cont_big --space 4d --race-laps 10 --seed 0 \
  --pop 16 --gens 25 --scenarios 32 --out runs/racing_search
python -m rl.codesign_report runs/racing_search --mujoco 3
```

The final command uses the checkpoint referenced by the new search and writes the held-out results and MuJoCo checks. To reproduce the paired generalization comparison, train the named policies using the [recorded configs](rl_inner_loop/results/run_data) and notebook cells, then run:

```sh
python -m rl.generalization runs/policies/cond_dr_s1 runs/policies/cont_long runs/policies/cont_big \
  --space 4d --n 64 --seed 7 --out runs/generalization.json
```

## Slides 10–11 — cave sensor co-design

The comparison freezes the evolutionary shaft winner's 126 mm arm and controller settings and swaps the sensor package. All eight runs use seed 0 and 0.01 lux. Each drone maps free space from simulated onboard rays and chooses continuous, clearance-checked moves. A target bearing guides approach. Confirmation starts a breadcrumb return. The experiment uses a known starting pose and dead reckoning from simulator-provided velocity and attitude. A planar scanner holds entry altitude. Thermal supplies a target bearing but cannot measure vertical clearance. The cave cutaways are for the audience.

```sh
python presentation/scripts/cave_sensor_controls.py --output runs/cave_sensor_comparison --workers 4
python scripts/check_presentation.py --cave-dir runs/cave_sensor_comparison
```

| Sensor package | Flat branch | Shaft, target 3.65 m below entry |
|---|---:|---:|
| 2D lidar + RGB | Timeout | Timeout |
| 2D lidar + thermal | 27.1 s | Timeout |
| Depth camera + thermal | 30.2 s | 38.1 s |
| 3D lidar + thermal | 28.1 s | 36.0 s |

Each time includes confirming the marker and returning to the entry. All three timeouts reached 85 s without confirmation. [Archived flight trajectories](../results/presentation_caves/flights) and [flat](../results/presentation_caves/Flat%20Branch.mp4) and [shaft](../results/presentation_caves/Vertical%20Shaft.mp4) videos can be inspected directly. The videos show four independent copies of one cave and jump forward near the deadline.

Optional, rerun the hardware/behavior selection that supplied the comparison airframe, or render both videos from the fresh flight records. Video rendering requires a working MuJoCo OpenGL backend.

```sh
python -m task2drone.cave_evolution --output runs/cave_study --seed 24 --generations 5 --workers 4
python presentation/scripts/cave_sensor_controls.py --study runs/cave_study --output runs/cave_from_study
python presentation/scripts/render_four_sensor_runs.py
```

## Integration checks

In an isolated macOS arm64 checkout with Python 3.11, MuJoCo 4.0.0 and NumPy 2.4.6, the test suite passed (248 tests). All 16 saved feasible payload/opening winners flew again. A fresh 1,024-flight budget sweep selected the same builds and paces in all 24 winner rows. All eight cave flights reproduced the displayed completion times and failures. The CPU JAX environment exercised two baseline flights and batched flight stepping. The RL figures and hardware renderings regenerated from the published records. The 3-billion-step GPU training run was not repeated for this integration check.

## Scope of the evidence

All flights are simulated. Catalog static bench data anchor the hardware model; continuous motor/battery/frame designs are interpolations. The generic continuous power model reads about 10% high on the baseline relative to its bench curve. The RL race uses one track and the cave comparison uses one matched seed per layout. Failures, estimates and held-out completion rates are retained so the reported advantages can be interpreted in context.
