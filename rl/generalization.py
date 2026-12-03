"""Does a design-conditioned policy generalize to continuous designs it was not trained on?

Samples N fresh feasible designs (seed differs from the training table's seed 0, and only designs that
fit the gate with a real margin), flies each policy on nominal + the teammates' 40 held-out scenarios,
and reports per-policy reliability and lap time over the same designs.

    python -m rl.generalization rl/runs/drone_rl_runs/cond_dr_s1 rl/runs/drone_rl_runs/cont_s0 [--n 64]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from rl import codesign as C
from rl import design_space as DS
from rl import env as E
from rl.evaluate import load_ckpt, scenario_pert


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gate-margin", type=float, default=0.03, help="only designs with >= this margin per side [m]")
    ap.add_argument("--out", default=None)
    ap.add_argument("--space", default="4d", choices=list(DS.SPACES))
    a = ap.parse_args()
    a.out = a.out or str(ROOT / "docs" / "rl_inner_loop" / "codesign" /
                         ("generalization.json" if a.space == "4d" else f"generalization_{a.space}.json"))
    _, raw = DS.catalog_x()
    mission = raw["designs"][0]["mission"]
    vs = DS.sample_feasible(a.n, mission, seed=a.seed, gate_margin=a.gate_margin, space_name=a.space)
    base, _ = E.load_cell()
    scen = np.array([E.NO_PERT.tolist()] + [scenario_pert(s) for s in raw["holdout_scenarios"]], np.float32)
    out = {"n_designs": len(vs), "seed": a.seed, "gate_margin_m": a.gate_margin,
           "designs": [v["x"] for v in vs], "policies": {}}
    for run in a.runs:
        ck = load_ckpt(Path(run) / "ckpt_best.pkl")
        cfg = E.Config(**{k: v for k, v in ck["env_cfg"].items() if k in E.Config._fields})
        prob = C.Problem(ck, raw, base, cfg, 1, horizon_s=35.0, pop=16)
        prob.scen = scen
        m = prob.simulate(vs)
        sr = np.array([r["success_rate"] for r in m])
        laps = np.array([r["lap_s"] if r["lap_s"] is not None else np.nan for r in m])
        summ = {"mean_success": float(sr.mean()), "designs_ge_95pct": int((sr >= 0.95).sum()),
                "designs_zero": int((sr == 0).sum()), "median_lap_s": float(np.nanmedian(laps)),
                "per_design": m}
        out["policies"][Path(run).name] = summ
        print(f"{Path(run).name:12s} mean held-out success {summ['mean_success']:.3f} | designs >=95%: "
              f"{summ['designs_ge_95pct']}/{len(vs)} | never lap: {summ['designs_zero']} | median lap {summ['median_lap_s']:.3f} s",
              flush=True)
    names = list(out["policies"])
    if len(names) == 2:
        a_, b_ = (np.array([r["lap_s"] or np.nan for r in out["policies"][n]["per_design"]]) for n in names)
        both = ~np.isnan(a_) & ~np.isnan(b_)
        print(f"on {both.sum()} designs both lap: median lap change {names[1]} - {names[0]} = {np.median(b_[both] - a_[both]):+.3f} s")
    Path(a.out).write_text(json.dumps(out, default=float))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
