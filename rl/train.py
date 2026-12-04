"""Train a PPO racing policy on the reliability cell. Designed for Colab GPUs; also runs on CPU.

Examples (from the repo root):
  # M1: fixed-hardware baseline design (nominal rank 7), nominal physics
  python -m rl.train --designs 7 --no-randomize --out rl/runs/m1_nominal_s0 --seed 0
  # same with domain randomization (teammates' i.i.d. bounds)
  python -m rl.train --designs 7 --out rl/runs/m1_dr_s0 --seed 0
  # design-conditioned policy over all 20 designs
  python -m rl.train --designs all --total-steps 600e6 --out rl/runs/cond_dr_s0
  # tiny CPU smoke run
  JAX_PLATFORMS=cpu python -m rl.train --designs 7 --num-envs 128 --num-steps 32 --total-steps 2e6 --out /tmp/smoke

Outputs in --out: config.json, metrics.jsonl (one line per chunk), ckpt_latest.pkl,
ckpt_best.pkl (best periodic nominal evaluation: laps completed, then mean lap time).
Checkpoints are plain numpy pickles: {"params", "norm", "env_cfg", "ppo_cfg", "meta"}.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from rl import env as E
from rl import ppo
from rl.evaluate import make_eval


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def save(path: Path, runner, env_cfg, ppo_cfg, meta):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"params": ppo.to_numpy(runner.params), "norm": ppo.to_numpy(runner.norm),
                     "env_cfg": env_cfg._asdict(), "ppo_cfg": {**ppo_cfg._asdict(), "hidden": list(ppo_cfg.hidden)},
                     "meta": meta}, f)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default=None, help="cell JSON (default: rl/data/cell_0.3kg_0.50m.json); "
                    "rl/data/cell_continuous.json = sampled continuous design space for co-design")
    ap.add_argument("--eval-designs", type=int, default=64, help="periodic eval uses at most this many training designs")
    ap.add_argument("--designs", default="7", help="'all' or comma-separated nominal ranks (1-based)")
    ap.add_argument("--no-randomize", action="store_true")
    ap.add_argument("--total-steps", type=float, default=200e6)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--num-steps", type=int, default=64)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--hidden", default="256,256")
    ap.add_argument("--episode-s", type=float, default=12.0)
    ap.add_argument("--random-start-frac", type=float, default=0.7)
    ap.add_argument("--gate-bonus", type=float, default=5.0)
    ap.add_argument("--crash-penalty", type=float, default=10.0)
    ap.add_argument("--time-penalty", type=float, default=0.01)
    ap.add_argument("--wide-gate-frac", type=float, default=0.5)
    ap.add_argument("--hard-gate-start-frac", type=float, default=0.4)
    ap.add_argument("--stall-s", type=float, default=3.0)
    ap.add_argument("--axis-w", type=float, default=1.0)
    ap.add_argument("--oriented-gates", action="store_true",
                    help="gate fit from the attitude-rotated frame footprint (use with the arm-angle cell)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=10, help="updates per jitted call")
    ap.add_argument("--eval-every", type=int, default=5, help="chunks between evaluations")
    ap.add_argument("--init", default=None, help="checkpoint to warm-start from (fine-tuning)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cell, raw = E.load_cell(a.cell) if a.cell else E.load_cell()
    nd = len(raw["designs"])
    designs = list(range(nd)) if a.designs == "all" else [int(x) - 1 for x in a.designs.split(",")]
    env_cfg = E.Config(episode_s=a.episode_s, randomize=not a.no_randomize,
                       random_start_frac=a.random_start_frac, gate_bonus=a.gate_bonus,
                       crash_penalty=a.crash_penalty, time_penalty=a.time_penalty,
                       wide_gate_frac=a.wide_gate_frac, hard_gate_start_frac=a.hard_gate_start_frac,
                       stall_s=a.stall_s, axis_w=a.axis_w, oriented_gates=a.oriented_gates)
    cfg = ppo.PPOConfig(num_envs=a.num_envs, num_steps=a.num_steps, total_steps=int(a.total_steps), lr=a.lr,
                        ent_coef=a.ent_coef, gamma=a.gamma, epochs=a.epochs, minibatches=a.minibatches,
                        hidden=tuple(int(x) for x in a.hidden.split(",")))
    eval_designs = designs[:: max(1, len(designs) // a.eval_designs)][: a.eval_designs]
    meta = {"designs_ranks": [d + 1 for d in designs] if len(designs) <= 64 else f"{len(designs)} designs", "cell": a.cell, "seed": a.seed, "git": git_rev(),
            "device": jax.devices()[0].device_kind, "platform": jax.devices()[0].platform,
            "jax": jax.__version__, "argv": vars(a)}
    (out / "config.json").write_text(json.dumps({"env": env_cfg._asdict(), "ppo": {**cfg._asdict(), "hidden": list(cfg.hidden)},
                                                 "meta": meta}, indent=1))
    print(json.dumps(meta), flush=True)

    v_reset, v_step, v_obs = E.make_batched(cell, env_cfg, jnp.asarray(designs))
    tx, init, update_chunk = ppo.make_trainer(cfg, v_reset, v_step, v_obs, E.obs_dim(cell))
    runner = jax.jit(init)(jax.random.PRNGKey(a.seed))
    if a.init:
        with open(a.init, "rb") as f:
            ck = pickle.load(f)
        params = jax.tree_util.tree_map(jnp.asarray, ck["params"])
        runner = runner._replace(params=params, opt_state=tx.init(params),
                                 norm=jax.tree_util.tree_map(jnp.asarray, ppo.ObsNorm(*ck["norm"])))
        meta["init"] = a.init
    chunk = jax.jit(update_chunk, static_argnums=1, donate_argnums=0)
    evaluate = make_eval(cell, env_cfg)

    n_chunks = max(1, cfg.num_updates // a.chunk)
    best = (-1, -np.inf)
    t_start = time.time()
    log = open(out / "metrics.jsonl", "a")
    for c in range(n_chunks):
        t0 = time.time()
        runner, ms = chunk(runner, a.chunk)
        ms = jax.tree_util.tree_map(lambda x: np.asarray(x), ms)
        dt = time.time() - t0
        steps = int(runner.update) * cfg.batch
        eps = max(1, ms["episodes"].sum())
        row = {"chunk": c, "update": int(runner.update), "env_steps": steps, "wall_s": time.time() - t_start,
               "sps": a.chunk * cfg.batch / dt, "episodes": int(ms["episodes"].sum()),
               "ep_return": float(ms["ep_return_sum"].sum() / eps),
               "gates_per_episode": float(ms["gate_passes"].sum() / eps),
               "crash_frac": float(ms["crashes"].sum() / eps), "collision_frac": float(ms["collisions"].sum() / eps),
               "wrong_gate_frac": float(ms["wrong_gate"].sum() / eps), "ground_frac": float(ms["ground"].sum() / eps),
               "timeout_frac": float(ms["timeouts"].sum() / eps), "stall_frac": float(ms["stalls"].sum() / eps), "laps": int(ms["laps"].sum()),
               "lap_time_mean": float(ms["lap_time_sum"].sum() / max(1, ms["laps"].sum())),
               "approx_kl": float(ms["approx_kl"].mean()), "vf_loss": float(ms["vf_loss"].mean()),
               "log_std": float(ms["log_std"][-1])}
        if c % a.eval_every == 0 or c == n_chunks - 1:
            res = evaluate(runner.params, runner.norm, eval_designs, [E.NO_PERT.tolist()] * len(eval_designs))
            succ = int(res["success"].sum())
            mlap = float(res["lap_time"][res["success"]].mean()) if succ else None
            row.update({"eval_success": succ, "eval_n": len(eval_designs), "eval_mean_lap": mlap,
                        "eval_passes_mean": float(res["passes"].mean())})
            score = (succ, -(mlap if mlap is not None else 1e9))
            if score > best:
                best = score
                save(out / "ckpt_best.pkl", runner, env_cfg, cfg, {**meta, **row})
            save(out / "ckpt_latest.pkl", runner, env_cfg, cfg, {**meta, **row})
        log.write(json.dumps(row) + "\n"); log.flush()
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
                       if k in ("update", "env_steps", "sps", "ep_return", "gates_per_episode", "crash_frac",
                                "stall_frac", "laps", "lap_time_mean", "eval_success", "eval_mean_lap", "eval_passes_mean")),
              flush=True)
    save(out / "ckpt_latest.pkl", runner, env_cfg, cfg, {**meta, "final": True})
    print("done in %.1f min" % ((time.time() - t_start) / 60), flush=True)


if __name__ == "__main__":
    main()
