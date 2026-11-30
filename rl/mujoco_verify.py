"""Sim-to-sim check: fly a trained JAX policy in the teammates' MuJoCo evaluator (CPU).

Uses task2drone's own create_sim / apply_scenario / run_flight, so scoring is exactly
theirs: MuJoCo contacts with gates/posts/ground, ordered gate crossings (GateRaceTracker),
energy limit, 35 s deadline. The policy sets QuadSim.external_action every 10 ms; QuadSim
then runs the same rate controller + mixer at 2 ms, which is what the JAX env does.

    python -m rl.mujoco_verify RUN_DIR [--ckpt best] [--designs 7] [--holdout N] [--video]

Writes RUN_DIR/mujoco_<ckpt>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np

from rl import env as E
from rl import ppo
from rl.evaluate import load_ckpt, scenario_pert


def make_policy(ck, cell, design):
    params = jax.tree_util.tree_map(jnp.asarray, ck["params"])
    norm = ppo.ObsNorm(*[jnp.asarray(x) for x in ck["norm"]])
    nominal = E.nominal_params(cell, design)

    @jax.jit
    def act(p, v, q, w, f, target, prev_action, t):
        s = E.EnvState(quad=E.jq.QuadState(p, v, q, w, f), t=t, steps=jnp.zeros((), jnp.int32), target=target,
                       passes=jnp.zeros((), jnp.int32), first_pass_t=-jnp.ones(()), lap_time=-jnp.ones(()),
                       prev_dist=jnp.zeros(()), prev_action=prev_action, design=jnp.asarray(design, jnp.int32),
                       pert=E.NO_PERT, gate_inner=cell.gate_inner, last_pass_t=jnp.zeros(()), nominal=nominal, plant=nominal)
        a = jnp.clip(ppo.policy_mean(params, norm, E.observe(cell, s)), -1, 1)
        thrust, rates = E._action_to_command(nominal, a)
        return a, thrust, rates

    @jax.jit
    def crossed(p0, p1, target):
        passed, _, _, _ = E._gate_events(cell, cell.clearance[design], p0, p1, target, cell.gate_inner)
        return passed

    return act, crossed


def fly(ck, cell, raw, design, scenario, record=False, on_sim=None):
    """on_sim(sim): optional hook called after the policy is installed (e.g. to wrap sim.step for recording)."""
    from task2drone.adapters.mujoco import create_sim, run_flight
    from task2drone.models import EvaluationRequest
    from task2drone.validation import Scenario, apply_scenario

    info = raw["designs"][design]
    req = EvaluationRequest.from_dict({"backend": "alan-mujoco-4.0.0-v3", "fidelity": "rigid-body-estimated-energy-v1",
                                       "inner_loop_settings": {}, "mission": info["mission"], "schema_version": "1.0",
                                       "seed": 0, "vehicle": info["vehicle"]})
    sim = create_sim(req, 8.0)
    apply_scenario(sim, Scenario.from_dict({"schema_version": "1.0", **scenario}))
    act, crossed = make_policy(ck, cell, design)
    state = {"k": 0, "target": 0, "prev": np.zeros(4, np.float32), "p_last": sim.data.qpos[:3].copy()}
    base_step = sim.step

    def policy_step(n=1):
        for _ in range(n):
            if state["k"] % E.SUBSTEPS == 0:
                d = sim.data
                p = d.qpos[:3].copy()
                if state["k"] > 0 and bool(crossed(state["p_last"], p, state["target"])):
                    state["target"] = (state["target"] + 1) % E.N_GATES
                state["p_last"] = p
                a, thrust, rates = act(p, d.qvel[:3].copy(), d.qpos[3:7].copy(), d.qvel[3:6].copy(),
                                       d.act[:4].copy(), state["target"], state["prev"], d.time)
                state["prev"] = np.asarray(a)
                sim.external_action = (float(thrust), np.asarray(rates, dtype=float))
            base_step(1)
            state["k"] += 1

    sim.step = policy_step
    if on_sim is not None:
        on_sim(sim)
    outcome = run_flight(req, 8.0, simulation=sim, record=record)
    return outcome


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--designs", default=None, help="comma-separated ranks; default = the run's training designs")
    ap.add_argument("--holdout", type=int, default=0, help="also fly the first N of the 40 held-out scenarios")
    a = ap.parse_args()
    run = Path(a.run_dir)
    ck = load_ckpt(run / f"ckpt_{a.ckpt}.pkl")
    cell, raw = E.load_cell()
    ranks = [int(x) for x in a.designs.split(",")] if a.designs else ck["meta"]["designs_ranks"]
    scenarios = [{"scenario_id": "nominal", "kind": "nominal"}] + raw["holdout_scenarios"][:a.holdout]
    rows = []
    t0 = time.time()
    for r in ranks:
        for sc in scenarios:
            o = fly(ck, cell, raw, r - 1, sc)
            rows.append({"rank": r, "scenario": sc["scenario_id"], "success": o.success, "lap_time_s": o.lap_time_s,
                         "lap_energy_wh": o.lap_energy_wh, "failure": o.failure_code,
                         "gates": [g for _, g in o.gates_passed]})
            print(f"rank {r:2d} {sc['scenario_id']:14s} success={o.success} lap={o.lap_time_s} "
                  f"failure={o.failure_code} gates={rows[-1]['gates']}", flush=True)
    out = run / f"mujoco_{a.ckpt}.json"
    out.write_text(json.dumps({"checkpoint": ck["meta"], "rows": rows, "seconds": time.time() - t0}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
