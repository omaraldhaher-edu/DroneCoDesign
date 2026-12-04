"""JAX plant vs. the teammates' MuJoCo evaluator plant, with drag, wind and perturbations on.

Both fly the same legacy cascaded controller on the cell's track. MuJoCo uses
task2drone's vehicle_mjcf + apply_scenario (the exact held-out perturbation path); JAX
uses params_from_physical with the fitted drag. The controller always uses nominal
parameters, matching apply_scenario (plant changes; controller does not).

    python -m rl.check_dynamics            # from the repo root, in the WSL venv
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from sim.codesign_sim import jax_control as jc  # noqa: E402
from sim.codesign_sim import jax_quad as jq  # noqa: E402

CELL = json.loads((ROOT / "rl" / "data" / "cell_0.3kg_0.50m.json").read_text())
LAP = 10.0
T = 14.0
DT = 0.002


def mujoco_traj(design, scenario):
    from task2drone.adapters.mujoco import create_sim
    from task2drone.models import EvaluationRequest
    from task2drone.validation import Scenario, apply_scenario
    req = EvaluationRequest.from_dict({"backend": "alan-mujoco-4.0.0-v3", "fidelity": "rigid-body-estimated-energy-v1",
                                       "inner_loop_settings": {}, "mission": design["mission"],
                                       "schema_version": "1.0", "seed": 0, "vehicle": design["vehicle"]})
    sim = create_sim(req, LAP)
    apply_scenario(sim, Scenario.from_dict({"schema_version": "1.0", **scenario}))
    gate_bodies = {sim.model.body(f"gate{i}").id for i in range(6)}
    out, contact = [], None
    for k in range(int(round(T / DT))):
        sim.step()
        out.append(sim.data.qpos[:3].copy())
        for c in sim.data.contact[:sim.data.ncon]:
            if {int(sim.model.geom_bodyid[c.geom1]), int(sim.model.geom_bodyid[c.geom2])} & gate_bodies:
                contact = k if contact is None else contact
    return np.array(out), contact


def jax_traj(design, scenario):
    tr = CELL["track"]
    path = jc.Figure8(tr["ax"], tr["ay"], tr["h"], tr["dz"])
    d = design
    nominal = jq.params_from_physical(d["mass_kg"], d["inertia_diag"], d["arm_length_m"],
                                      d["max_thrust_per_motor_n"], d["torque_coeff_m"], d["motor_time_const_s"],
                                      drag_body=d["fluid"]["drag_quad"])
    ms = scenario.get("mass_scale", 1.0)
    plant = jq.params_from_physical(d["mass_kg"] * ms, np.array(d["inertia_diag"]) * ms, d["arm_length_m"],
                                    d["max_thrust_per_motor_n"], d["torque_coeff_m"],
                                    d["motor_time_const_s"] * scenario.get("motor_lag_scale", 1.0),
                                    drag_body=np.array(d["fluid"]["drag_quad"]) * scenario.get("drag_scale", 1.0),
                                    wind=[*scenario.get("wind_xy_m_s", [0, 0]), 0.0],
                                    thrust_eff=scenario.get("thrust_scale", 1.0))
    start = jnp.array(tr["start"])

    def body(c, i):
        s, yaw = c
        t = i * DT
        u, yaw = jc.controller(nominal, s, jc.reference(t, start, LAP, path=path), yaw)
        s = jq.step(plant, s, u, DT)
        return (s, yaw), s.p

    (_, _), ps = jax.lax.scan(body, (jq.initial_state(start), 0.0), jnp.arange(int(round(T / DT))))
    return np.asarray(ps)


def main():
    scenarios = {
        "nominal": {"scenario_id": "nominal", "kind": "nominal"},
        "combined-stress": {"scenario_id": "combined", "kind": "stress", "mass_scale": 1.08, "thrust_scale": .85,
                            "motor_lag_scale": 1.5, "drag_scale": 1.5, "wind_xy_m_s": [4., -4.]},
        "holdout-3003": CELL["holdout_scenarios"][2],
    }
    rows = []
    for rank in (1, 7, 20):
        design = CELL["designs"][rank - 1]
        for name, sc in scenarios.items():
            mj, contact = mujoco_traj(design, sc)
            jx = jax_traj(design, sc)
            n = len(mj) if contact is None else contact   # compare only before MuJoCo contact
            err = np.linalg.norm(mj[:n] - jx[:n], axis=1)
            rows.append((rank, name, float(np.sqrt(np.mean(err**2))), float(err.max()), contact))
            when = "none" if contact is None else f"at t={contact*DT:.2f}s (compared before it)"
            print(f"rank {rank:2d} {name:16s} RMS {rows[-1][2]*1000:7.2f} mm  max {rows[-1][3]*1000:7.2f} mm"
                  f"  MuJoCo gate contact: {when}", flush=True)
    # Drag ablation: how far apart would they be if JAX ignored drag?
    design = CELL["designs"][6]
    d0 = dict(design, fluid=dict(design["fluid"], drag_quad=[0.0, 0.0, 0.0]))
    mj, k = mujoco_traj(design, scenarios["combined-stress"])
    err = np.linalg.norm(mj[:k] - jax_traj(d0, scenarios["combined-stress"])[:k], axis=1)
    print(f"ablation: rank 7 combined-stress with JAX drag OFF: RMS {np.sqrt(np.mean(err**2))*1000:.1f} mm, "
          f"max {err.max()*1000:.1f} mm")


if __name__ == "__main__":
    main()
