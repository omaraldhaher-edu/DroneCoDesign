"""Generate notebooks/colab_train.ipynb (kept as code so the notebook stays reviewable in diffs).

    python rl/make_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


cells = [
    md("""
# RL inner loop: training on Colab GPU

Trains PPO racing policies for the reliability cell (0.3 kg payload, 0.50 m gate) using the
pure-JAX quad dynamics. Plan: `docs/rl_inner_loop/PLAN.md`; log: `docs/rl_inner_loop/WORKLOG.md`.

**Runtime → Change runtime type → GPU** (T4 is fine; L4/A100 faster). All outputs go to
Google Drive (`MyDrive/drone_rl_runs/`) so a disconnect only loses the current chunk.
"""),
    code("""
from google.colab import drive
drive.mount('/content/drive')
RUNS = '/content/drive/MyDrive/drone_rl_runs'
import os; os.makedirs(RUNS, exist_ok=True)
"""),
    md("""
## Get the code

Option A (default): clone the `rl-inner-loop` branch from the public repo. Re-running this cell
pulls the latest commits.

Option B: upload `drone_rl_code.zip` to `MyDrive/` and unzip it. Build the zip locally with
`bash rl/make_colab_zip.sh`.
"""),
    code("""
import os, subprocess
SRC = 'A'   # 'A' = git clone (default), 'B' = zip from Drive
os.chdir('/content')
if SRC == 'A':
    if os.path.exists('DroneCoDesign/.git'):
        subprocess.run(['git', '-C', 'DroneCoDesign', 'pull', '-q'], check=True)
    else:
        subprocess.run(['rm', '-rf', 'DroneCoDesign'], check=True)
        subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'rl-inner-loop',
                        'https://github.com/omaraldhaher-edu/DroneCoDesign.git'], check=True)
    print(subprocess.run(['git', '-C', 'DroneCoDesign', 'log', '-1', '--oneline'],
                         capture_output=True, text=True).stdout)
else:
    subprocess.run(['rm', '-rf', 'DroneCoDesign'], check=True)
    subprocess.run(['unzip', '-q', '-o', '/content/drive/MyDrive/drone_rl_code.zip', '-d', 'DroneCoDesign'], check=True)
    print(open('DroneCoDesign/rl/VERSION').read())
os.chdir('/content/DroneCoDesign')
"""),
    code("""
!pip -q install optax
import jax; print(jax.__version__, jax.devices())
"""),
    md("""
## Day 2, step 1 (M1): fixed-hardware baseline design (nominal rank 7)

Go criterion: at least 95% laps on nominal physics, with eval_success = 1 and a stable eval_mean_lap.
The teammates' tuned controller laps this design in 5.754 s nominal.
"""),
    code("""
!python -m rl.train --designs 7 --no-randomize --total-steps 150e6 --out {RUNS}/m1_nominal_s0 --seed 0
"""),
    code("""
# Same design with domain randomization (teammates' i.i.d. bounds)
!python -m rl.train --designs 7 --total-steps 200e6 --out {RUNS}/m1_dr_s0 --seed 0
!python -m rl.evaluate {RUNS}/m1_dr_s0 --designs 7 --holdout
"""),
    md("""
## Day 2, step 2: noise floor (seed variance on the same design)
"""),
    code("""
for s in (1, 2, 3, 4):
    !python -m rl.train --designs 7 --total-steps 200e6 --out {RUNS}/m1_dr_s{s} --seed {s}
    !python -m rl.evaluate {RUNS}/m1_dr_s{s} --designs 7 --holdout
"""),
    md("""
## Day 2, step 4 to Day 3: design-conditioned policy over all 20 designs
"""),
    code("""
!python -m rl.train --designs all --total-steps 600e6 --out {RUNS}/cond_dr_s0 --seed 0
!python -m rl.evaluate {RUNS}/cond_dr_s0 --designs all --holdout
"""),
    code("""
# Optional second seed of the conditioned policy (needed to call a ranking stable)
!python -m rl.train --designs all --total-steps 600e6 --out {RUNS}/cond_dr_s1 --seed 1
!python -m rl.evaluate {RUNS}/cond_dr_s1 --designs all --holdout
"""),
    md("""
## Day 3: per-design fine-tunes of the finalists (warm start from the conditioned policy)

Replace `FINALISTS` with the top ranks from the conditioned evaluation.
"""),
    code("""
FINALISTS = [1, 2, 7, 20]
for r in FINALISTS:
    for s in (0, 1):
        !python -m rl.train --designs {r} --total-steps 60e6 --init {RUNS}/cond_dr_s0/ckpt_best.pkl --lr 1e-4 --out {RUNS}/ft_r{r}_s{s} --seed {s}
        !python -m rl.evaluate {RUNS}/ft_r{r}_s{s} --designs {r} --holdout
"""),
    md("""
## Co-design: one policy over the continuous design space (Dec 2)

Trains a design-conditioned policy over 2048 sampled designs (arm, prop, motor thrust, battery) from
`rl/data/cell_continuous.json`, warm-started from the all-designs catalog policy. About 31 min on a T4 (1e9 steps).
The outer-loop optimizer (`rl/codesign.py`) then runs locally on CPU using this checkpoint.
The warm-start checkpoint is read from `MyDrive/drone_rl_runs/cond_dr_s1/ckpt_best.pkl`.
"""),
    code("""
!python -m rl.train --cell rl/data/cell_continuous.json --designs all --init {RUNS}/cond_dr_s1/ckpt_best.pkl --lr 2e-4 --total-steps 1e9 --eval-designs 64 --out {RUNS}/cont_s0 --seed 0
"""),
    code("""
# Optional second seed (noise floor for the co-design result), about 31 min
!python -m rl.train --cell rl/data/cell_continuous.json --designs all --init {RUNS}/cond_dr_s1/ckpt_best.pkl --lr 2e-4 --total-steps 1e9 --eval-designs 64 --out {RUNS}/cont_s1 --seed 1
"""),
    md("""
### Longer / larger continuous-design policies (for the final report)

`cont_long`: same network, 3e9 steps, warm start (about 1.5 h on a T4).
`cont_big`: 512x512 network from scratch, 3e9 steps (about 2-3 h on a T4; check the printed sps).
Run one at a time and keep the tab open. To resume after a disconnect, re-run setup, then the same
command with `--init {RUNS}/<run>/ckpt_latest.pkl --out {RUNS}/<run>_b`.
"""),
    code("""
!python -m rl.train --cell rl/data/cell_continuous.json --designs all --init {RUNS}/cond_dr_s1/ckpt_best.pkl --lr 2e-4 --total-steps 3e9 --eval-designs 64 --out {RUNS}/cont_long --seed 2
"""),
    code("""
!python -m rl.train --cell rl/data/cell_continuous.json --designs all --hidden 512,512 --total-steps 3e9 --eval-designs 64 --out {RUNS}/cont_big --seed 3
"""),
    md("""
### Arm-angle design space (overnight run)

Adds the arm angle (stretched X: 30-60 deg) as a fifth design variable, and checks gate fit with the
frame's footprint rotated by the drone's attitude (`--oriented-gates`), so a narrow frame can slip through
a gate it would not fit sideways. The observation gains four design features (pitch inertia, angle,
half-width, half-length), so this policy is trained from scratch: 512x512, 5e9 steps
(about 2.2 h on an L4, longer on a T4). The second cell is an optional second seed.
"""),
    code("""
!python -m rl.train --cell rl/data/cell_angle.json --designs all --oriented-gates --hidden 512,512 --total-steps 5e9 --eval-designs 64 --out {RUNS}/angle_big --seed 4
"""),
    code("""
# Optional second seed
!python -m rl.train --cell rl/data/cell_angle.json --designs all --oriented-gates --hidden 512,512 --total-steps 5e9 --eval-designs 64 --out {RUNS}/angle_big_s1 --seed 5
"""),
    md("## Learning curves"),
    code("""
import json, glob, matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for f in sorted(glob.glob(f'{RUNS}/*/metrics.jsonl')):
    rows = [json.loads(l) for l in open(f)]
    name = f.split('/')[-2]
    x = [r['env_steps'] / 1e6 for r in rows]
    ax[0].plot(x, [r['ep_return'] for r in rows], label=name)
    ax[1].plot(x, [r['gates_per_episode'] for r in rows])
    ev = [(r['env_steps'] / 1e6, r['eval_mean_lap']) for r in rows if r.get('eval_mean_lap')]
    if ev: ax[2].plot(*zip(*ev), 'o-')
ax[0].set_title('episode return'); ax[1].set_title('gates / episode'); ax[2].set_title('eval lap time [s]')
for a in ax: a.set_xlabel('env steps [M]')
ax[0].legend(fontsize=7); plt.tight_layout(); plt.show()
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "notebooks" / "colab_train.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print("wrote", out.relative_to(ROOT))
