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
if sys.platform.startswith("linux"):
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


def footprint_np(q, arm, angle, prop_r, axis):
    """numpy twin of env.footprint_extents for one world axis (MuJoCo quaternion w,x,y,z)."""
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    c, s = np.cos(angle), np.sin(angle)
    m = np.array([[c, -s, 0], [-c, s, 0], [c, s, 0], [-c, -s, 0]]) * arm
    m[:, 2] = E.PROP_Z
    m = m @ R.T
    disc = prop_r * np.sqrt(max(0.0, 1.0 - float(axis @ R[:, 2]) ** 2))
    props = np.max(np.abs(m @ axis)) + disc
    core = np.abs(axis @ R) @ np.array(E.CORE_HALF)
    return max(props, core)


class _AngledAdapter:
    """Context manager: run the teammates' MuJoCo evaluator on a stretched-X design without editing it.
    Places the motors at the arm angle (vehicle_to_design) and replaces the bounding-sphere aperture rule of
    GateRaceTracker by the attitude-rotated footprint rule used in training (env.Config.oriented_gates).
    Physical contacts (gates, posts, ground) are MuJoCo's own and use the real prop geometry either way."""

    def __init__(self, info):
        self.angle = np.radians(info["arm_angle_deg"])
        self.arm, self.prop_r = info["arm_length_m"], info["prop_radius_m"]
        self.sim = None

    def __enter__(self):
        import dataclasses
        import math

        import task2drone.adapters.mujoco as T
        self.T, self.saved = T, (T.vehicle_to_design, T.GateRaceTracker)
        orig_v2d, Base, ctx = T.vehicle_to_design, T.GateRaceTracker, self
        T.vehicle_to_design = lambda vehicle: dataclasses.replace(orig_v2d(vehicle), arm_angle=float(ctx.angle))

        class OrientedTracker(Base):
            def update(self, previous, current, t0, t1, e0, e1):
                if self.failure_code or self.lap_time_s is not None:
                    return
                before, after = np.asarray(previous), np.asarray(current)
                q = ctx.sim.data.qpos[3:7].copy()
                crossings = []
                for index, gate in enumerate(self.gates):
                    normal = np.array([math.cos(gate.yaw), math.sin(gate.yaw), 0])
                    lateral = np.array([-math.sin(gate.yaw), math.cos(gate.yaw), 0])
                    a = float((before - gate.pos) @ normal)
                    b = float((after - gate.pos) @ normal)
                    if not a < 0 <= b:
                        continue
                    fraction = -a / (b - a)
                    offset = before + fraction * (after - before) - gate.pos
                    h_lat = gate.inner / 2 - footprint_np(q, ctx.arm, ctx.angle, ctx.prop_r, lateral)
                    h_vert = gate.inner / 2 - footprint_np(q, ctx.arm, ctx.angle, ctx.prop_r, np.array([0.0, 0, 1]))
                    if h_lat <= 0 or h_vert <= 0 or abs(offset @ lateral) > h_lat or abs(offset[2]) > h_vert:
                        continue
                    crossings.append((fraction, index))
                for fraction, index in sorted(crossings):
                    expected = len(self.passed) % len(self.gates)
                    if index != expected:
                        self.failure_code = "GATE_ORDER"
                        return
                    time_s = t0 + fraction * (t1 - t0)
                    energy_wh = e0 + fraction * (e1 - e0)
                    self.passed.append((time_s, index))
                    if self._first_time is None:
                        self._first_time, self._first_energy = time_s, energy_wh
                    elif len(self.passed) == len(self.gates) + 1:
                        self.lap_time_s = time_s - self._first_time
                        self.lap_energy_wh = energy_wh - self._first_energy
                        self.finish_time_s, self.finish_energy_wh = time_s, energy_wh
                        return

        T.GateRaceTracker = OrientedTracker
        return self

    def __exit__(self, *exc):
        self.T.vehicle_to_design, self.T.GateRaceTracker = self.saved


def fly(ck, cell, raw, design, scenario, record=False, on_sim=None):
    """on_sim(sim): optional hook called after the policy is installed (e.g. to wrap sim.step for recording)."""
    info = raw["designs"][design]
    if "arm_angle_deg" in info:
        with _AngledAdapter(info) as ctx:
            return _fly(ck, cell, raw, design, scenario, record, on_sim, ctx)
    return _fly(ck, cell, raw, design, scenario, record, on_sim, None)


def _fly(ck, cell, raw, design, scenario, record, on_sim, ctx):
    from task2drone.adapters.mujoco import create_sim, run_flight
    from task2drone.models import EvaluationRequest
    from task2drone.validation import Scenario, apply_scenario

    info = raw["designs"][design]
    req = EvaluationRequest.from_dict({"backend": "alan-mujoco-4.0.0-v3", "fidelity": "rigid-body-estimated-energy-v1",
                                       "inner_loop_settings": {}, "mission": info["mission"], "schema_version": "1.0",
                                       "seed": 0, "vehicle": info["vehicle"]})
    sim = create_sim(req, 8.0)
    if ctx is not None:
        ctx.sim = sim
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
