# Running RL training on Google Colab

## Setup (once per session)

1. Open the notebook in Colab: **File → Open notebook → GitHub**, enter `omaraldhaher-edu/DroneCoDesign`, choose branch `rl-inner-loop`, then pick `notebooks/colab_train.ipynb`.
   Direct link: <https://colab.research.google.com/github/omaraldhaher-edu/DroneCoDesign/blob/rl-inner-loop/notebooks/colab_train.ipynb>
2. **Runtime → Change runtime type → T4 GPU**, or L4/A100 if available.
3. Run the first three cells in order:
   - **Mount Drive.** Approve access. Results go to `MyDrive/drone_rl_runs/`.
   - **Get the code.** This clones the branch; re-running it pulls the latest commits.
   - **Install.** Installs `optax` and prints the JAX devices. You should see a `CudaDevice`. If it shows `CpuDevice`, the GPU runtime isn't active.

## Running

Run the experiment cells top to bottom. Each one writes to its own folder in `MyDrive/drone_rl_runs/`.

| Cell | Purpose | Folder |
|---|---|---|
| M1 nominal | Fixed-baseline design (rank 7), nominal physics | `m1_nominal_s0` |
| M1 + randomization | Same design with the teammates' perturbations, then held-out eval | `m1_dr_s0` |
| Seed sweep | 4 more seeds of M1 + randomization (noise floor) | `m1_dr_s1..4` |
| Conditioned | One policy for all 20 designs, then held-out eval | `cond_dr_s0`, `cond_dr_s1` |
| Fine-tunes | Warm-started finalists (edit `FINALISTS` first) | `ft_r<rank>_s<seed>` |
| Learning curves | Plots every run's metrics | — |

**Progress.** Each printed line is one training chunk.
- `eval_success=1` means the deterministic policy completed a nominal lap from the standard start.
- `eval_mean_lap` is that lap time. The tuned controller's time for rank 7 is 5.754 s.

**Go/no-go for M1:** `eval_success=1` with a stable `eval_mean_lap` before moving on to the conditioned policy.

**Disconnects.**
- Checkpoints (`ckpt_latest.pkl`, `ckpt_best.pkl`) and `metrics.jsonl` are saved to Drive during training.
- After a disconnect, rerun the three setup cells. To restart a run, use a new `--out` folder. To continue from a checkpoint instead, add `--init <folder>/ckpt_latest.pkl`.

**Useful flags** (`python -m rl.train --help` lists all):
- `--total-steps` sets the training length.
- `--num-envs` sets the number of parallel environments; lower it if the GPU runs out of memory.
- Reward and curriculum knobs: `--axis-w`, `--wide-gate-frac`, `--stall-s`, `--time-penalty`.

## Bringing results back

Download the run folders from `MyDrive/drone_rl_runs/` into `DroneCoDesign/rl/runs/` locally. The folder is gitignored. Then, from WSL:

```bash
python -m rl.evaluate rl/runs/<run> --holdout          # if not already done on Colab
python -m rl.mujoco_verify rl/runs/<run> --holdout 10  # MuJoCo check (CPU, local)
python -m rl.compare rl/runs/cond_dr_s0 rl/runs/cond_dr_s1 --noise-floor-s <sd from seed sweep>
```
