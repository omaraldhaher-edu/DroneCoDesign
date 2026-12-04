"""Deterministic policy evaluation in the JAX env, scored like the teammates' run_flight.

A flight starts at the standard start (on the pad, at rest) and runs until the ordered lap
completes, a failure occurs, or 35 s (their mission max_time 25 s + 10 s allowance).

    python -m rl.evaluate RUN_DIR [--ckpt best|latest] [--designs all] [--holdout]

writes RUN_DIR/eval_<ckpt>.json with per-design nominal results and, with --holdout,
results on the teammates' 40 exact held-out scenarios (seeds 3001-3040).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from rl import env as E
from rl import ppo

HORIZON_S = 35.0
FAIL_CODES = ("ok", "collision", "gate_order", "ground", "out_of_bounds", "lap_incomplete")


def scenario_pert(sc: dict):
    w = sc.get("wind_xy_m_s", [0.0, 0.0])
    return [sc.get("mass_scale", 1.0), sc.get("thrust_scale", 1.0), sc.get("motor_lag_scale", 1.0),
            sc.get("drag_scale", 1.0), w[0], w[1]]


def make_eval(cell: E.Cell, cfg: E.Config, horizon_s: float = HORIZON_S):
    cfg = cfg._replace(episode_s=1e9, stall_s=1e9)  # scored like run_flight: 35 s, no stall cut
    n_steps = int(round(horizon_s / E.CTRL_DT))

    def one(params, norm, design, pert):
        s = E.reset(cell, cfg, jax.random.PRNGKey(0), design, pert=pert, standard_start=True, train=False)

        def body(c, _):
            s, done, code, t_fail = c
            a = ppo.policy_mean(params, norm, E.observe(cell, s))
            ns, _, d, info = E.step(cell, cfg, s, a)
            oob = info["crash"] & ~info["collide"] & ~info["wrong"] & ~info["ground"]
            new_code = jnp.select([info["lap_done"], info["collide"], info["wrong"], info["ground"], oob],
                                  [0, 1, 2, 3, 4], 5)
            ended = (info["lap_done"] | info["crash"]) & ~done
            code = jnp.where(ended, new_code, code)
            t_fail = jnp.where(ended, ns.t, t_fail)
            ns = jax.tree_util.tree_map(lambda x, y: jnp.where(done, x, y), s, ns)
            return (ns, done | ended, code, t_fail), None

        (s, done, code, t_end), _ = jax.lax.scan(body, (s, False, 5, HORIZON_S), None, length=n_steps)
        return {"success": code == 0, "code": code, "lap_time": s.lap_time, "passes": s.passes, "t_end": t_end}

    batched = jax.jit(jax.vmap(one, in_axes=(None, None, 0, 0)))

    def run(params, norm, designs, perts):
        """designs: (N,) int, perts: (N,6). Returns dict of numpy arrays."""
        out = batched(params, norm, jnp.asarray(designs, jnp.int32), jnp.asarray(perts, jnp.float32))
        return {k: np.asarray(v) for k, v in out.items()}

    return run


def summarize(designs, res, raw, label):
    rows = []
    for i, d in enumerate(designs):
        info = raw["designs"][int(d)]
        rows.append({"rank": int(d) + 1, "id": info["id"], "scenario": label,
                     "success": bool(res["success"][i]), "lap_time_s": float(res["lap_time"][i]) if res["success"][i] else None,
                     "failure": FAIL_CODES[int(res["code"][i])], "passes": int(res["passes"][i]),
                     "tuned_nominal_lap_s": info["tuned"]["nominal_lap_time_s"]})
    return rows


def load_ckpt(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--designs", default="all", help="'all' or comma-separated nominal ranks (1-based)")
    ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args()
    run = Path(a.run_dir)
    ck = load_ckpt(run / f"ckpt_{a.ckpt}.pkl")
    cell, raw = E.load_cell()
    cfg = E.Config(**ck["env_cfg"])
    nd = len(raw["designs"])
    designs = list(range(nd)) if a.designs == "all" else [int(x) - 1 for x in a.designs.split(",")]
    ev = make_eval(cell, cfg)
    t0 = time.time()
    nominal = ev(ck["params"], ck["norm"], designs, [E.NO_PERT.tolist()] * len(designs))
    out = {"checkpoint": ck["meta"], "nominal": summarize(designs, nominal, raw, "nominal")}
    if a.holdout:
        scs = raw["holdout_scenarios"]
        D = np.repeat(designs, len(scs))
        P = np.tile(np.array([scenario_pert(s) for s in scs]), (len(designs), 1))
        res = ev(ck["params"], ck["norm"], D, P)
        rows = summarize(D, res, raw, "holdout")
        for r, (j) in zip(rows, np.tile(np.arange(len(scs)), len(designs))):
            r["scenario"] = scs[j]["scenario_id"]
        out["holdout"] = rows
        agg = {}
        for d in designs:
            rr = [r for r in rows if r["rank"] == d + 1]
            laps = [r["lap_time_s"] for r in rr if r["success"]]
            agg[d + 1] = {"successes": len(laps), "trials": len(rr),
                          "median_lap_s": float(np.median(laps)) if laps else None}
        out["holdout_by_rank"] = agg
    out["eval_seconds"] = time.time() - t0
    path = run / f"eval_{a.ckpt}.json"
    path.write_text(json.dumps(out, indent=1))
    for r in out["nominal"]:
        print(f"rank {r['rank']:2d} nominal: {r['failure']:14s} lap={r['lap_time_s']} (tuned {r['tuned_nominal_lap_s']:.3f})")
    if a.holdout:
        for k, v in out["holdout_by_rank"].items():
            print(f"rank {k:2d} holdout: {v['successes']}/{v['trials']} median lap {v['median_lap_s']}")
    print("wrote", path)


if __name__ == "__main__":
    main()
