"""Continuous design space for co-design, fitted to the teammates' bench catalog.

Design vector x = (arm_length_m, prop_diameter_m, motor_thrust_n, battery_energy_wh):
  arm   frame arm (center to rotor);           frame mass/cost linear in arm (3 catalog frames)
  prop  propeller diameter;                    must satisfy prop <= sqrt(2) * arm (rotor overlap rule)
  F     max thrust of ONE motor+prop+ESC unit;  unit mass/cost linear in F (3 catalog pairs),
        max electrical power P = k * F^1.5 / prop  (momentum theory, k fitted to the catalog)
  E     6S LiPo energy;                        battery mass/cost/max-current linear in E (3 Tattu packs)

The vehicle is assembled exactly like task2drone.catalog.build_vehicle (fixed avionics 0.12 kg / 8 W / $40,
payload, toy inertia, clearance = arm + prop radius) and screened with the teammates' static constraints
(cost, mass, thrust-to-weight, supply power). Body drag (per-axis quadratic, as fitted to MuJoCo's fluid
model in rl/export_cell.py) is regressed on the design from the 20 exported catalog vehicles.

    python -m rl.design_space            # print fit quality against the catalog
    python -m rl.design_space --make-cell rl/data/cell_continuous.json --n 2048   # training design table
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CATALOG_CELL = ROOT / "rl" / "data" / "cell_0.3kg_0.50m.json"

# --- bench catalog (task2drone.bench.bench_catalog) -------------------------------------------------------
PAIRS = {  # unit mass kg, unit cost $, unit max thrust N, unit max power W, prop diameter m
    "emax_2207_1700_hq5543": (0.0514, 21.99, 15.0692, 616.795, 0.1397),
    "emax_2207_1900_dal5046": (0.0516, 21.99, 15.3736, 699.494, 0.1270),
    "emax_2807_1300_hq743": (0.0696, 29.49, 20.0923, 882.120, 0.1778),
}
BATTS = {  # mass kg, cost $, energy Wh, max current A   (all 6S, 22.2 V)
    "tattu_1050_6s": (0.180, 33.99, 23.31, 136.5),
    "tattu_1300_6s": (0.203, 35.99, 28.86, 208.0),
    "tattu_2200_6s": (0.346, 45.99, 48.84, 330.0),
}
FRAMES = {"estimated_5in": (0.10, 45.0, 0.105), "estimated_6in": (0.14, 60.0, 0.12), "estimated_7in": (0.20, 80.0, 0.15)}
V_NOM = 22.2
AVIONICS = dict(mass=0.12, power=8.0, cost=40.0)
KM, TAU = 0.016, 0.030          # torque coefficient and motor lag: identical for every catalog design

NAMES = ("arm_m", "prop_m", "motor_thrust_n", "battery_wh")
LO = np.array([0.095, 0.110, 11.0, 15.0])
HI = np.array([0.160, 0.190, 22.0, 55.0])


def _line(x, y):
    a = np.vstack([np.ones_like(x), x]).T
    return np.linalg.lstsq(a, y, rcond=None)[0]


_p = np.array(list(PAIRS.values()))
_b = np.array(list(BATTS.values()))
_f = np.array(list(FRAMES.values()))
FIT = {
    "frame_mass": _line(_f[:, 2], _f[:, 0]), "frame_cost": _line(_f[:, 2], _f[:, 1]),
    "unit_mass": _line(_p[:, 2], _p[:, 0]), "unit_cost": _line(_p[:, 2], _p[:, 1]),
    "power_k": float(np.mean(_p[:, 3] * _p[:, 4] / _p[:, 2] ** 1.5)),
    "batt_mass": _line(_b[:, 2], _b[:, 0]), "batt_cost": _line(_b[:, 2], _b[:, 1]), "batt_amp": _line(_b[:, 2], _b[:, 3]),
}


def _drag_fit():
    """Regress MuJoCo-fitted quadratic drag (x and z axes) on [1, arm, prop, total mass]."""
    raw = json.loads(CATALOG_CELL.read_text())
    X, Y = [], []
    for d in raw["designs"]:
        v = d["vehicle"]
        X.append([1.0, v["arm_length_m"], v["propeller_diameter_m"], v["total_mass_kg"]])
        Y.append([d["fluid"]["drag_quad"][0], d["fluid"]["drag_quad"][2]])
    X, Y = np.array(X), np.array(Y)
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    rel = np.abs(X @ coef - Y) / Y
    return coef, float(rel.max())


DRAG_COEF, DRAG_FIT_MAX_REL = _drag_fit()


def vehicle(x, payload_kg=0.3):
    """Physical vehicle from a design vector; same assembly rules as task2drone.catalog.build_vehicle."""
    arm, prop, F, E = (float(v) for v in x)
    unit_mass = FIT["unit_mass"] @ [1, F]
    unit_cost = FIT["unit_cost"] @ [1, F]
    unit_power = FIT["power_k"] * F ** 1.5 / prop
    b_mass, b_cost, b_amp = (FIT[k] @ [1, E] for k in ("batt_mass", "batt_cost", "batt_amp"))
    f_mass, f_cost = FIT["frame_mass"] @ [1, arm], FIT["frame_cost"] @ [1, arm]
    mass = 4 * unit_mass + b_mass + f_mass + AVIONICS["mass"] + payload_kg
    central = (mass - 4 * unit_mass) * 0.04 ** 2
    rp, yaw = 2 * unit_mass * arm ** 2 + central, 4 * unit_mass * arm ** 2 + central
    drag_x, drag_z = np.array([1.0, arm, prop, mass]) @ DRAG_COEF
    cost = 4 * unit_cost + b_cost + f_cost + AVIONICS["cost"]
    return {
        "x": [arm, prop, F, E], "mass_kg": mass, "inertia_diag": [rp, rp, yaw], "max_thrust_per_motor_n": F,
        "arm_length_m": arm, "prop_radius_m": prop / 2, "clearance_m": arm + prop / 2,
        "torque_coeff_m": KM, "motor_time_const_s": TAU, "thrust_to_weight": 4 * F / (mass * 9.80665),
        "unit_max_power_w": unit_power, "propulsion_max_power_w": 4 * unit_power,
        "avionics_power_w": AVIONICS["power"], "battery_energy_wh": E, "battery_max_current_a": b_amp,
        "cost_usd": cost, "cost_breakdown_usd": {"four_motor_prop_esc_units": 4 * unit_cost, "battery": b_cost,
                                                 "frame": f_cost, "fixed_avionics": AVIONICS["cost"]},
        "fluid": {"drag_quad": [drag_x, drag_x, drag_z], "source": "regression on 20 MuJoCo-fitted catalog vehicles"},
    }


def violations(v, mission, gate_inner=0.5, gate_margin=0.0):
    """g <= 0 means feasible. Teammates' static constraints + rotor overlap + fits-through-the-narrow-gate."""
    arm, prop = v["x"][0], v["x"][1]
    return {
        "cost_usd": v["cost_usd"] - mission["max_cost_usd"],
        "mass_kg": v["mass_kg"] - mission["max_mass_kg"],
        "thrust_to_weight": mission["min_thrust_to_weight"] - v["thrust_to_weight"],
        "supply_power_w": v["propulsion_max_power_w"] + v["avionics_power_w"] - V_NOM * v["battery_max_current_a"],
        "rotor_overlap_m": prop - math.sqrt(2) * arm,
        "gate_clearance_m": v["clearance_m"] + gate_margin - gate_inner / 2,
    }


def resolved_vehicle(v, payload_kg=0.3, model_version=None):
    """task2drone ResolvedVehicle dict (for MuJoCo verification with the teammates' create_sim)."""
    raw = json.loads(CATALOG_CELL.read_text())
    ref = raw["designs"][0]["vehicle"]
    return {**ref, "components": {"propulsion_pair_id": "continuous_motor", "battery_id": "continuous_battery",
                                  "frame_id": "continuous_frame"},
            "model_version": model_version or "synthetic-fixture-v1", "total_mass_kg": v["mass_kg"],
            "payload_mass_kg": payload_kg, "inertia_diagonal_kg_m2": v["inertia_diag"],
            "total_max_thrust_n": 4 * v["max_thrust_per_motor_n"], "battery_energy_wh": v["battery_energy_wh"],
            "nominal_voltage_v": V_NOM, "battery_max_current_a": v["battery_max_current_a"],
            "propulsion_max_power_w": v["propulsion_max_power_w"], "arm_length_m": v["arm_length_m"],
            "propeller_diameter_m": 2 * v["prop_radius_m"], "cost_breakdown_usd": v["cost_breakdown_usd"]}


def catalog_x():
    """Design vectors of the 20 catalog designs of the reliability cell, in nominal-rank order."""
    raw = json.loads(CATALOG_CELL.read_text())
    out = []
    for d in raw["designs"]:
        c = d["components"]
        p, b, f = PAIRS[c["propulsion_pair_id"]], BATTS[c["battery_id"]], FRAMES[c["frame_id"]]
        out.append([f[2], p[4], p[2], b[2]])
    return np.array(out), raw


def make_cell(designs, out_path, base=CATALOG_CELL):
    """Write a cell JSON (same schema as rl/export_cell.py) whose design table is `designs`."""
    raw = json.loads(Path(base).read_text())
    keep = {k: raw[k] for k in ("schema", "case", "environment_id", "track", "lap_rule", "max_time_s",
                                "iid_bounds", "holdout_scenarios") if k in raw}
    mission = raw["designs"][0]["mission"]
    rows = []
    for i, v in enumerate(designs):
        rows.append({**v, "id": "x=" + ",".join(f"{t:.4g}" for t in v["x"]), "nominal_rank": i + 1,
                     "role": "continuous", "mission": mission, "vehicle": resolved_vehicle(v)})
    Path(out_path).write_text(json.dumps({**keep, "designs": rows, "source": "rl/design_space.py"}))
    return out_path


def sample_feasible(n, mission, seed=0, gate_margin=-0.02):
    """Uniform samples of the box, kept if statically feasible. gate_margin < 0 keeps designs slightly too
    wide for the gate so the policy also sees (and learns to fail gracefully on) the boundary."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        x = LO + rng.random(4) * (HI - LO)
        v = vehicle(x)
        if all(g <= 0 for g in violations(v, mission, gate_margin=gate_margin).values()):
            out.append(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-cell", default=None)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    xs, raw = catalog_x()
    print("fit vs the 20 catalog vehicles (max relative error):")
    errs = {"mass": [], "inertia_rp": [], "thrust": [], "cost": [], "power": [], "clearance": []}
    for x, d in zip(xs, raw["designs"]):
        v, ref = vehicle(x), d["vehicle"]
        errs["mass"].append(v["mass_kg"] / ref["total_mass_kg"] - 1)
        errs["inertia_rp"].append(v["inertia_diag"][0] / ref["inertia_diagonal_kg_m2"][0] - 1)
        errs["thrust"].append(4 * v["max_thrust_per_motor_n"] / ref["total_max_thrust_n"] - 1)
        errs["cost"].append(v["cost_usd"] / d["cost_usd"] - 1)
        errs["power"].append(v["propulsion_max_power_w"] / ref["propulsion_max_power_w"] - 1)
        errs["clearance"].append(v["clearance_m"] / d["clearance_m"] - 1)
    for k, e in errs.items():
        print(f"  {k:11s} {100 * np.max(np.abs(e)):6.2f} %")
    print(f"  drag (x,z)  {100 * DRAG_FIT_MAX_REL:6.2f} %")
    if a.make_cell:
        mission = raw["designs"][0]["mission"]
        ds = sample_feasible(a.n, mission, a.seed)
        make_cell(ds, a.make_cell)
        x = np.array([d["x"] for d in ds])
        print(f"wrote {a.make_cell}: {len(ds)} feasible designs; ranges", np.round(x.min(0), 3), np.round(x.max(0), 3),
              "T/W", round(min(d['thrust_to_weight'] for d in ds), 2), "-", round(max(d['thrust_to_weight'] for d in ds), 2))


if __name__ == "__main__":
    main()
