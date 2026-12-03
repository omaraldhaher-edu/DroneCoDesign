"""Outer loop: CMA-ES over the continuous design vector, scored by the design-conditioned RL policy.

Each candidate x = (arm, prop, motor thrust, battery Wh) -> vehicle (rl/design_space.py) -> flown by the RL
policy in the JAX sim on nominal + K randomized scenarios -> feedback to the optimizer:
  lap time      median lap over successful flights [s]
  energy        median electrical energy per lap [Wh] (teammates' power model: avionics + P_max * mean(frac^1.5))
  cost          parts cost [$]
  reliability   fraction of flights that complete the ordered lap
Constraints (penalties): teammates' static constraints (cost, mass, T/W, supply power), rotor overlap,
fits through the narrow gate, reliability >= --min-success, and the battery must last --race-laps laps
with the mission's 10% energy reserve.

Objective  J = lap/LAP_REF + w_energy * energy/E_REF + w_cost * cost/C_REF + penalties
(references = the fixed-hardware design flown by the same policy, so J = 1 + w_e + w_c for the baseline).

    python -m rl.codesign RUN_DIR [--settings speed,balanced,budget,efficiency] [--race-laps 10]

Writes docs/rl_inner_loop/codesign/<run>/results.json and figures.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cma
import jax
import jax.numpy as jnp
import numpy as np

from rl import design_space as DS
from rl import env as E
from rl import ppo
from rl.evaluate import load_ckpt, scenario_pert

SETTINGS = {                 # (w_energy, w_cost)
    "speed": (0.0, 0.0),
    "balanced": (0.5, 0.5),
    "budget": (0.0, 2.0),
    "efficiency": (2.0, 0.0),
}
PENALTY = 10.0


def design_arrays(vs):
    """Per-design arrays (same features as env.load_cell) + unit power for the energy model."""
    mass = np.array([v["mass_kg"] for v in vs]); inertia = np.array([v["inertia_diag"] for v in vs])
    fmax = np.array([v["max_thrust_per_motor_n"] for v in vs]); arm = np.array([v["arm_length_m"] for v in vs])
    drag = np.array([v["fluid"]["drag_quad"] for v in vs]); clr = np.array([v["clearance_m"] for v in vs])
    angled = "arm_angle_deg" in vs[0]
    angle_deg = np.array([v.get("arm_angle_deg", 45.0) for v in vs])
    feats = E.design_features(mass, inertia, fmax, arm, clr, drag, *(
        (angle_deg, np.array([v["half_width_m"] for v in vs]), np.array([v["half_length_m"] for v in vs]))
        if angled else ()))
    f32 = lambda a: jnp.asarray(a, jnp.float32)
    cell_part = dict(mass=f32(mass), inertia=f32(inertia), arm=f32(arm), fmax=f32(fmax),
                     km=f32([v["torque_coeff_m"] for v in vs]), tau=f32([v["motor_time_const_s"] for v in vs]),
                     drag=f32(drag), clearance=f32(clr), features=f32(feats),
                     angle=f32(np.radians(angle_deg)), prop_r=f32([v["prop_radius_m"] for v in vs]))
    power = f32([v["unit_max_power_w"] for v in vs])
    return cell_part, power


def make_evaluator(base: E.Cell, cfg: E.Config, horizon_s: float):
    cfg = cfg._replace(episode_s=1e9, stall_s=1e9)
    n_steps = int(round(horizon_s / E.CTRL_DT))

    def one(params, norm, cell, unit_power, design, pert):
        s = E.reset(cell, cfg, jax.random.PRNGKey(0), design, pert=pert, standard_start=True, train=False)
        fm, up = cell.fmax[design], unit_power[design]

        def body(c, _):
            s, done, code, e_lap = c
            a = ppo.policy_mean(params, norm, E.observe(cell, s))
            ns, _, d, info = E.step(cell, cfg, s, a)
            frac = jnp.clip(ns.quad.f / fm, 0.0, 1.0)
            power = DS.AVIONICS["power"] + 4 * up * jnp.mean(frac ** 1.5)
            in_lap = (s.first_pass_t >= 0) & ~done
            e_lap = e_lap + jnp.where(in_lap, power * E.CTRL_DT / 3600.0, 0.0)
            oob = info["crash"] & ~info["collide"] & ~info["wrong"] & ~info["ground"]
            new_code = jnp.select([info["lap_done"], info["collide"], info["wrong"], info["ground"], oob],
                                  [0, 1, 2, 3, 4], 5)
            ended = (info["lap_done"] | info["crash"]) & ~done
            code = jnp.where(ended, new_code, code)
            ns = jax.tree_util.tree_map(lambda x, y: jnp.where(done, x, y), s, ns)
            return (ns, done | ended, code, e_lap), None

        (s, done, code, e_lap), _ = jax.lax.scan(body, (s, False, 5, 0.0), None, length=n_steps)
        return {"success": code == 0, "code": code, "lap_time": s.lap_time, "lap_energy_wh": e_lap}

    @jax.jit
    def run(params, norm, cell_part, unit_power, designs, perts):
        cell = base._replace(**cell_part)
        return jax.vmap(one, in_axes=(None, None, None, None, 0, 0))(params, norm, cell, unit_power, designs, perts)

    return run


class Problem:
    def __init__(self, ck, raw, base, cfg, n_scen=16, horizon_s=10.0, seed=1234, pop=16):
        self.params = jax.tree_util.tree_map(jnp.asarray, ck["params"])
        self.norm = ppo.ObsNorm(*[jnp.asarray(x) for x in ck["norm"]])
        self.mission = raw["designs"][0]["mission"]
        b = raw["iid_bounds"]
        rng = np.random.default_rng(seed)
        keys = ("mass_scale", "thrust_scale", "motor_lag_scale", "drag_scale", "wind_x_m_s", "wind_y_m_s")
        lo, hi = np.array([b[k][0] for k in keys]), np.array([b[k][1] for k in keys])
        self.scen = np.vstack([E.NO_PERT, lo + rng.random((n_scen, 6)) * (hi - lo)]).astype(np.float32)
        self.pop = pop
        self.run = make_evaluator(base, cfg, horizon_s)
        self.cache = {}
        self.n_sim = 0

    def simulate(self, vs):
        """Metrics for a list of vehicles (padded to a fixed batch so jit compiles once)."""
        out = []
        for i in range(0, len(vs), self.pop):
            chunk = vs[i:i + self.pop]
            pad = chunk + [chunk[-1]] * (self.pop - len(chunk))
            cell_part, power = design_arrays(pad)
            S = len(self.scen)
            designs = np.repeat(np.arange(self.pop), S)
            perts = np.tile(self.scen, (self.pop, 1))
            r = self.run(self.params, self.norm, cell_part, power, jnp.asarray(designs, jnp.int32), jnp.asarray(perts))
            r = {k: np.asarray(v).reshape(self.pop, S) for k, v in r.items()}
            self.n_sim += len(chunk)
            for j in range(len(chunk)):
                ok = r["success"][j]
                out.append({"success_rate": float(ok.mean()), "nominal_success": bool(ok[0]),
                            "lap_s": float(np.median(r["lap_time"][j][ok])) if ok.any() else None,
                            "lap_energy_wh": float(np.median(r["lap_energy_wh"][j][ok])) if ok.any() else None,
                            "fail_codes": np.bincount(r["code"][j], minlength=6).tolist()})
        return out

    def score(self, xs, w_e, w_c, ref, race_laps, min_success):
        """xs: (n,4) physical design vectors -> list of records with objective J."""
        vs = [DS.vehicle(x) for x in xs]
        viol = [DS.violations(v, self.mission) for v in vs]
        feas = [i for i, g in enumerate(viol) if all(val <= 0 for val in g.values())]
        sims = dict(zip(feas, self.simulate([vs[i] for i in feas]))) if feas else {}
        recs = []
        for i, (v, g) in enumerate(zip(vs, viol)):
            rec = {"x": [float(t) for t in v["x"]], "cost_usd": v["cost_usd"], "mass_kg": v["mass_kg"],
                   "thrust_to_weight": v["thrust_to_weight"], "clearance_m": v["clearance_m"],
                   "battery_wh": v["battery_energy_wh"], "violations": g}
            if i not in sims:
                scale = {"cost_usd": 100, "mass_kg": 0.5, "thrust_to_weight": 1, "supply_power_w": 1000,
                         "rotor_overlap_m": 0.05, "gate_clearance_m": 0.05}
                rec.update(feasible=False, J=PENALTY * (2 + sum(max(0, val) / scale[k] for k, val in g.items())))
                recs.append(rec)
                continue
            m = sims[i]
            rec.update(feasible=True, **m)
            if m["lap_s"] is None:
                rec["J"] = PENALTY * (2 - m["success_rate"])
            else:
                laps_per_battery = (1 - self.mission["energy_reserve_fraction"]) * v["battery_energy_wh"] / m["lap_energy_wh"]
                rec["laps_per_battery"] = laps_per_battery
                J = m["lap_s"] / ref["lap_s"] + w_e * m["lap_energy_wh"] / ref["lap_energy_wh"] + w_c * v["cost_usd"] / ref["cost_usd"]
                J += PENALTY * max(0.0, min_success - m["success_rate"])
                if race_laps > 0:
                    J += PENALTY * max(0.0, race_laps - laps_per_battery) / race_laps
                rec["J"] = J
            recs.append(rec)
        return recs


class Space:
    """Search box in normalized coordinates over the free design variables.
    fixed: {name: value} held constant. fix_tw: if set, motor thrust is solved so that every design has this
    thrust-to-weight (motor thrust is then not a search variable)."""

    def __init__(self, name="4d", fixed=None, fix_tw=None):
        self.name = name
        self.names, self.lo, self.hi = DS.space(name)
        self.fixed = {self.names.index(k): v for k, v in (fixed or {}).items()}
        self.motor = self.names.index("motor_thrust_n")
        self.fix_tw = fix_tw
        held = set(self.fixed) | ({self.motor} if fix_tw else set())
        self.free = [i for i in range(len(self.names)) if i not in held]
        self.dim = len(self.free)

    def to_x(self, u):
        x = self.lo + 0.5 * (self.hi - self.lo)
        x[self.free] = self.lo[self.free] + np.clip(u, 0, 1) * (self.hi - self.lo)[self.free]
        for i, v in self.fixed.items():
            x[i] = v
        if self.fix_tw:
            x[self.motor] = DS.thrust_for_tw(x, self.fix_tw, self.motor)
        return x


SPACE = Space()


def to_x(u):
    return SPACE.to_x(u)


def optimize_cmaes(prob, w_e, w_c, ref, a, seed):
    es = cma.CMAEvolutionStrategy([0.5] * SPACE.dim, 0.3, {"bounds": [0, 1], "popsize": a.pop, "seed": seed + 1,
                                                    "maxiter": a.gens, "verbose": -9})
    hist, best = [], None
    while not es.stop():
        U = es.ask()
        recs = prob.score(np.array([to_x(u) for u in U]), w_e, w_c, ref, a.race_laps, a.min_success)
        es.tell(U, [r["J"] for r in recs])
        for r in recs:
            if best is None or r["J"] < best["J"]:
                best = r
        hist.append({"gen": len(hist), "best_J": best["J"], "gen_best_J": min(r["J"] for r in recs), "evals": recs})
    return best, hist


def optimize_random(prob, w_e, w_c, ref, a, seed):
    rng = np.random.default_rng(seed)
    U = rng.random((a.pop * a.gens, SPACE.dim))
    recs = prob.score(np.array([to_x(u) for u in U]), w_e, w_c, ref, a.race_laps, a.min_success)
    best, curve = None, []
    for r in recs:
        if best is None or r["J"] < best["J"]:
            best = r
        curve.append(best["J"])
    return best, curve, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--settings", default="speed,balanced,budget,efficiency")
    ap.add_argument("--race-laps", type=float, default=10.0, help="battery must last this many laps (10%% reserve)")
    ap.add_argument("--min-success", type=float, default=0.95)
    ap.add_argument("--scenarios", type=int, default=32, help="randomized scenarios per candidate (+ nominal)")
    ap.add_argument("--horizon-s", type=float, default=10.0)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--gens", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-random", action="store_true", help="skip the random-search baseline")
    ap.add_argument("--out", default=None)
    ap.add_argument("--space", default=None, choices=list(DS.SPACES),
                    help="design space (default: 'angle' if the policy was trained on an arm-angle cell, else '4d')")
    ap.add_argument("--fix", action="append", default=[], metavar="NAME=VALUE",
                    help="hold a design variable constant, e.g. --fix motor_thrust_n=15.3736 (repeatable)")
    ap.add_argument("--fix-tw", default=None,
                    help="solve motor thrust so every design has this thrust-to-weight ('baseline' = rank 7's)")
    ap.add_argument("--tag", default="", help="suffix for the output folder name")
    a = ap.parse_args()
    run = Path(a.run_dir)
    out = Path(a.out or ROOT / "docs" / "rl_inner_loop" / "codesign" / f"{run.name}_laps{a.race_laps:g}{a.tag}")
    out.mkdir(parents=True, exist_ok=True)
    ck = load_ckpt(run / f"ckpt_{a.ckpt}.pkl")
    env_cfg = E.Config(**{k: v for k, v in ck["env_cfg"].items() if k in E.Config._fields})
    space_name = a.space or ("angle" if "angle" in str((ck.get("meta") or {}).get("cell", "")) else "4d")
    a.space = space_name
    base, _ = E.load_cell()
    cat_x, raw = DS.catalog_x(space_name)
    global SPACE
    if a.fix_tw is not None:
        a.fix_tw = DS.vehicle(cat_x[6])["thrust_to_weight"] if a.fix_tw == "baseline" else float(a.fix_tw)
    SPACE = Space(space_name, {k: float(v) for k, v in (f.split("=") for f in a.fix)}, a.fix_tw)
    print(f"space {space_name}: free variables {[SPACE.names[i] for i in SPACE.free]}, fixed "
          f"{ {SPACE.names[i]: v for i, v in SPACE.fixed.items()} }, fixed T/W {a.fix_tw}", flush=True)
    prob = Problem(ck, raw, base, env_cfg, a.scenarios, a.horizon_s, pop=a.pop)
    t0 = time.time()

    # references: the catalog designs (incl. the fixed baseline, nominal rank 7) flown by the same policy
    catalog = prob.score(cat_x, 0, 0, {"lap_s": 1, "lap_energy_wh": 1, "cost_usd": 1}, 0, 0)
    for r, d in zip(catalog, raw["designs"]):
        r.update(rank=d["nominal_rank"], id=d["id"], tuned_lap_s=d["tuned"]["nominal_lap_time_s"],
                 tuned_lap_energy_wh=d["tuned"].get("nominal_lap_energy_wh"))
    base_rec = catalog[6]
    if base_rec.get("lap_s") is None:
        raise SystemExit("policy does not fly the baseline design; cannot normalize the objective")
    ref = {k: base_rec[k] for k in ("lap_s", "lap_energy_wh", "cost_usd")}
    print(f"baseline (rank 7) under this policy: lap {ref['lap_s']:.3f} s, {ref['lap_energy_wh']:.3f} Wh/lap, "
          f"${ref['cost_usd']:.2f}, success {base_rec['success_rate']:.2f}  [{time.time() - t0:.0f}s]", flush=True)

    results = {"run": str(run), "ckpt": a.ckpt, "args": vars(a), "ref": ref, "catalog": catalog,
               "design_names": SPACE.names, "lo": SPACE.lo.tolist(), "hi": SPACE.hi.tolist(),
               "space": space_name, "fixed": {SPACE.names[i]: v for i, v in SPACE.fixed.items()}, "fix_tw": a.fix_tw,
               "settings": {}}
    for name in a.settings.split(","):
        w_e, w_c = SETTINGS[name]
        best, hist = optimize_cmaes(prob, w_e, w_c, ref, a, a.seed)
        entry = {"weights": {"energy": w_e, "cost": w_c}, "cmaes_best": best, "cmaes_history": hist}
        msg = f"[{name}] CMA-ES best J={best['J']:.3f} x={np.round(best['x'], 3).tolist()} lap={best.get('lap_s')} " \
              f"Wh/lap={best.get('lap_energy_wh')} cost={best['cost_usd']:.1f} succ={best.get('success_rate')}"
        if not a.no_random:
            rbest, curve, _ = optimize_random(prob, w_e, w_c, ref, a, a.seed + 99)
            entry.update(random_best=rbest, random_curve=curve)
            msg += f" | random best J={rbest['J']:.3f}"
        # baseline and catalog under the same objective
        cat_J = prob.score(cat_x, w_e, w_c, ref, a.race_laps, a.min_success)
        entry["catalog_J"] = [r["J"] for r in cat_J]
        entry["baseline_J"] = cat_J[6]["J"]
        results["settings"][name] = entry
        print(msg + f" | catalog best J={min(entry['catalog_J']):.3f} baseline J={entry['baseline_J']:.3f} "
              f"[{time.time() - t0:.0f}s, {prob.n_sim} sims]", flush=True)
        (out / "results.json").write_text(json.dumps(results, default=float))
    print("wrote", out / "results.json")


if __name__ == "__main__":
    main()
