"""Export the 0.3 kg / 0.50 m reliability cell into a self-contained JSON for RL.

Run from the repo root (needs mujoco + this repo; not needed on Colab):
    python -m rl.export_cell

The output (rl/data/cell_0.3kg_0.50m.json) contains everything the JAX env needs, so
Colab does not have to import task2drone or MuJoCo:
  * the track (gate poses, openings, bar size, start, figure-eight parameters);
  * the 20 feasible designs: archived mass/inertia/thrust, airframe clearance radius,
    and drag coefficients *measured from MuJoCo's fluid model* for that exact vehicle
    MJCF (the teammates' evaluator gets its drag from that model);
  * the tuned-controller baselines: nominal lap time/energy/plan and held-out summaries;
  * the i.i.d. perturbation bounds and the 40 exact held-out scenarios.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results" / "reliable_hardware_v1"
OUT = ROOT / "rl" / "data" / "cell_0.3kg_0.50m.json"


def fit_fluid(model_xml: str) -> dict:
    """Probe MuJoCo's fluid forces on the free-flying quad and fit per-axis coefficients.

    Linear:  F_i = -(c_lin_i + c_quad_i |v_i|) v_i  (body axes; fit along each axis)
    Angular: T_i = -(a_lin_i + a_quad_i |w_i|) w_i
    A diagonal probe checks whether MuJoCo's quadratic term uses |v_i| or |v|.
    """
    import mujoco

    m = mujoco.MjModel.from_xml_string(model_xml)
    d = mujoco.MjData(m)
    speeds = np.array([0.5, 1, 2, 4, 8, 12, 16, 20, 25])

    def probe(lin=None, ang=None):
        mujoco.mj_resetData(m, d)
        d.qpos[3:7] = [1, 0, 0, 0]
        if lin is not None:
            d.qvel[0:3] = lin
        if ang is not None:
            d.qvel[3:6] = ang
        mujoco.mj_forward(m, d)
        return d.qfrc_passive[0:3].copy(), d.qfrc_passive[3:6].copy()

    def fit(values, forces):
        # -F = c_lin v + c_quad v|v|  (least squares, both >= 0 expected)
        A = np.stack([values, values * np.abs(values)], 1)
        coef, *_ = np.linalg.lstsq(A, -forces, rcond=None)
        resid = np.max(np.abs(A @ coef + forces)) / max(1e-12, np.max(np.abs(forces)))
        return coef, resid

    lin, quad, ang_lin, ang_quad, worst = [], [], [], [], 0.0
    for axis in range(3):
        e = np.eye(3)[axis]
        fl = np.array([probe(lin=s * e)[0][axis] for s in speeds])
        c, r = fit(speeds, fl)
        lin.append(c[0]); quad.append(c[1]); worst = max(worst, r)
        rates = speeds  # rad/s
        ta = np.array([probe(ang=s * e)[1][axis] for s in rates])
        c, r = fit(rates, ta)
        ang_lin.append(c[0]); ang_quad.append(c[1])
    # Diagonal probe: compare per-axis |v_i| v_i model against MuJoCo.
    v = np.array([10.0, 6.0, 3.0])
    f_mj = probe(lin=v)[0]
    f_axis = -(np.array(lin) * v + np.array(quad) * np.abs(v) * v)
    f_norm = -(np.array(lin) * v + np.array(quad) * np.linalg.norm(v) * v)
    err_axis = float(np.linalg.norm(f_axis - f_mj) / np.linalg.norm(f_mj))
    err_norm = float(np.linalg.norm(f_norm - f_mj) / np.linalg.norm(f_mj))
    return {
        "drag_lin": lin, "drag_quad": quad,
        "ang_drag_lin": ang_lin, "ang_drag_quad": ang_quad,
        "axis_fit_max_rel_residual": float(worst),
        "diagonal_probe_rel_err_per_axis_model": err_axis,
        "diagonal_probe_rel_err_norm_model": err_norm,
        "quad_form": "per_axis" if err_axis <= err_norm else "norm",
    }


def main():
    import sys
    sys.path.insert(0, str(ROOT))
    from task2drone.adapters.mujoco import vehicle_mjcf, vehicle_to_design
    from task2drone.models import EvaluationRequest
    from task2drone.tracks import track_profile

    plans = json.loads((ARCHIVE / "plans.json").read_text())
    protocol = json.loads((ARCHIVE / "protocol.json").read_text())
    holdout = json.loads((ARCHIVE / "holdout_summary.json").read_text())
    selection = json.loads((ARCHIVE / "selection.json").read_text())

    env_id = plans[0]["request"]["mission"]["environment_id"]
    assert all(p["request"]["mission"]["environment_id"] == env_id for p in plans)
    profile = track_profile(env_id)
    path, track = profile.build()
    gates = [{"pos": list(map(float, g.pos)), "yaw": float(g.yaw), "inner": float(g.inner),
              "bar": float(g.bar)} for g in track.gates]

    designs = []
    for rank, plan in enumerate(plans, 1):
        req = EvaluationRequest.from_dict(plan["request"])
        veh = req.vehicle
        dd = vehicle_to_design(veh)
        fluid = fit_fluid(vehicle_mjcf(veh, track))
        c = veh.components
        designs.append({
            "id": f"{c.propulsion_pair_id}|{c.battery_id}|{c.frame_id}",
            "nominal_rank": rank,
            "role": plan["role"],
            "components": c.to_dict(),
            "mass_kg": veh.total_mass_kg,
            "inertia_diag": list(veh.inertia_diagonal_kg_m2),
            "max_thrust_per_motor_n": veh.total_max_thrust_n / 4,
            "arm_length_m": veh.arm_length_m,
            "prop_radius_m": veh.propeller_diameter_m / 2,
            "torque_coeff_m": dd.torque_coeff,
            "motor_time_const_s": dd.motor_time_const,
            "thrust_to_weight": veh.total_max_thrust_n / (veh.total_mass_kg * 9.81),
            "clearance_m": dd.arm_length + dd.prop_radius,   # GateRaceTracker airframe radius
            "cost_usd": veh.cost_usd,
            "battery_energy_wh": veh.battery_energy_wh,
            "fluid": fluid,
            "tuned": {
                "nominal_lap_time_s": plan["nominal_lap_time_s"],
                "nominal_lap_energy_wh": plan["nominal_lap_energy_wh"],
                "plan": plan["plan"],
            },
            "vehicle": plan["request"]["vehicle"],   # full archived vehicle, for MuJoCo replay
            "mission": plan["request"]["mission"],
        })
        print(f"rank {rank:2d} {designs[-1]['id']:55s} m={veh.total_mass_kg:.3f} "
              f"T/W={designs[-1]['thrust_to_weight']:.2f} quad={np.round(fluid['drag_quad'], 5)} "
              f"form={fluid['quad_form']} ({fluid['diagonal_probe_rel_err_per_axis_model']:.3f}/"
              f"{fluid['diagonal_probe_rel_err_norm_model']:.3f})")

    out = {
        "schema": "rl-cell-v1",
        "case": protocol["case"],
        "environment_id": env_id,
        "track": {"ax": profile.ax, "ay": profile.ay, "h": profile.h, "dz": profile.dz,
                  "gates": gates, "start": [0.0, -3.0, 0.1]},
        "lap_rule": "ordered gates 0..5 then 0; lap time = first-gate to return; aperture shrunk by clearance_m",
        "max_time_s": plans[0]["request"]["mission"]["max_time_s"],
        "designs": designs,
        "iid_bounds": {"mass_scale": [0.95, 1.05], "thrust_scale": [0.90, 1.05],
                       "motor_lag_scale": [0.80, 1.25], "drag_scale": [0.70, 1.30],
                       "wind_x_m_s": [-2.0, 2.0], "wind_y_m_s": [-2.0, 2.0]},
        "holdout_scenarios": protocol["holdout"],
        "tuned_holdout_summary": holdout,
        "tuned_selection": selection,
        "source": "results/reliable_hardware_v1 (teammates' archive)",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT.relative_to(ROOT), f"({len(designs)} designs, {len(gates)} gates)")


if __name__ == "__main__":
    main()
