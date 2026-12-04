"""Report for rl/codesign.py runs: held-out JAX evaluation of the winners, MuJoCo check, figures, table.

    python -m rl.codesign_report docs/rl_inner_loop/codesign/<run> [--mujoco 5]

Finalists = the fixed baseline (nominal rank 7), the best catalog design and the CMA-ES optimum of each
objective setting. Each is flown by the same RL policy on the teammates' 40 held-out scenarios (+ nominal,
35 s horizon, never used by the optimizer) and optionally in the teammates' MuJoCo evaluator.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rl import codesign as C
from rl import design_space as DS
from rl import env as E
from rl.evaluate import load_ckpt, scenario_pert

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
LABELS = {"arm_m": ("arm", 3), "arm_angle_deg": ("angle °", 1), "prop_m": ("prop", 3),
          "motor_thrust_n": ("motor N", 1), "battery_wh": ("battery Wh", 1)}
COLORS = {"speed": "#2a78d6", "balanced": "#1baf7a", "budget": "#eda100", "efficiency": "#e87ba4"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def held_out(prob, vs, raw):
    prob.scen = np.array([E.NO_PERT.tolist()] + [scenario_pert(s) for s in raw["holdout_scenarios"]], np.float32)
    return prob.simulate(vs)


def mujoco_check(ck, vs, raw, n):
    from rl.mujoco_verify import fly
    tmp = Path("/tmp/codesign_finalists.json")
    DS.make_cell(vs, tmp)
    cell, craw = E.load_cell(tmp)
    scen = [{"scenario_id": "nominal", "kind": "nominal"}] + raw["holdout_scenarios"][:n]
    out = []
    for i in range(len(vs)):
        rows = [fly(ck, cell, craw, i, s) for s in scen]
        ok = [r for r in rows if r.success]
        out.append({"laps": f"{len(ok)}/{len(rows)}",
                    "lap_s": float(np.median([r.lap_time_s for r in ok])) if ok else None,
                    "lap_energy_wh": float(np.median([r.lap_energy_wh for r in ok])) if ok else None,
                    "failures": [r.failure_code for r in rows if not r.success]})
        print("  mujoco", i, out[-1], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--mujoco", type=int, default=0, help="also fly finalists in MuJoCo: nominal + N held-out")
    ap.add_argument("--figures-only", action="store_true", help="only redraw the figures from results.json")
    a = ap.parse_args()
    out = Path(a.result_dir)
    res = json.loads((out / "results.json").read_text())
    run = Path(res["run"])
    cat_x, raw = DS.catalog_x(res.get("space", "4d"))
    names = res.get("design_names", DS.NAMES)
    if a.figures_only:
        figures(res, out, cat_x)
        return
    ck = load_ckpt(run / f"ckpt_{res['ckpt']}.pkl")
    env_cfg = E.Config(**{k: v for k, v in ck["env_cfg"].items() if k in E.Config._fields})
    base, _ = E.load_cell()
    prob = C.Problem(ck, raw, base, env_cfg, 1, horizon_s=35.0, pop=8)
    ref = res["ref"]
    race_laps = res["args"]["race_laps"]

    # ---------------------------------------------------------------- finalists
    fin = [{"label": "fixed baseline (catalog rank 7)", "setting": None, "x": cat_x[6].tolist()}]
    for name, s in res["settings"].items():
        cj = np.array(s["catalog_J"])
        k = int(np.argmin(cj))
        fin.append({"label": f"best catalog design [{name}] (rank {k + 1})", "setting": name, "x": cat_x[k].tolist()})
        fin.append({"label": f"CMA-ES optimum [{name}]", "setting": name, "x": s["cmaes_best"]["x"]})
    seen, uniq = {}, []
    for f in fin:
        key = tuple(np.round(f["x"], 5))
        if key in seen:
            seen[key]["label"] += " = " + f["label"]
            continue
        seen[key] = f
        uniq.append(f)
    vs = [DS.vehicle(f["x"]) for f in uniq]
    ho = held_out(prob, vs, raw)
    mj = mujoco_check(ck, vs, raw, a.mujoco) if a.mujoco else [None] * len(vs)
    rows = []
    for f, v, h, m in zip(uniq, vs, ho, mj):
        lpb = 0.9 * v["battery_energy_wh"] / h["lap_energy_wh"] if h["lap_energy_wh"] else None
        rows.append({**f, "cost_usd": v["cost_usd"], "mass_kg": v["mass_kg"], "tw": v["thrust_to_weight"],
                     "clearance_m": v["clearance_m"], "holdout": h, "laps_per_battery": lpb, "mujoco": m})
    (out / "finalists.json").write_text(json.dumps(rows, indent=1, default=float))

    # ---------------------------------------------------------------- markdown
    t7 = raw["designs"][6]["tuned"]
    md = [f"# Co-design results: `{run.name}`, race of {race_laps:g} laps", "",
          "Design vector: " + ", ".join(names) + "." + (f" Fixed: {res['fixed']}." if res.get("fixed") else "")
          + (f" Motor thrust solved for thrust-to-weight {res['fix_tw']:.3f}." if res.get("fix_tw") else ""),
          f"Objective weights are relative to the fixed baseline flown by the same policy "
          f"(lap {ref['lap_s']:.3f} s, {ref['lap_energy_wh']:.3f} Wh/lap, ${ref['cost_usd']:.2f}).",
          f"Reference: the teammates' tuned controller on the baseline: lap {t7['nominal_lap_time_s']:.3f} s, "
          f"{t7['nominal_lap_energy_wh']:.3f} Wh/lap, $208.95.", "",
          "Held-out = the teammates' 40 held-out scenarios + nominal (41 flights), never used by the optimizer.", "",
          "| design | " + " | ".join(LABELS[n][0] for n in names) + " | cost $ | T/W | held-out laps | lap s | Wh/lap | laps/battery |"
          + (" MuJoCo laps | MuJoCo lap s |" if a.mujoco else ""),
          "|---|" + "---:|" * (len(names) + 6) + ("---:|---:|" if a.mujoco else "")]
    for r in rows:
        h, x = r["holdout"], r["x"]
        f = lambda v, p=3: "—" if v is None else f"{v:.{p}f}"
        xs = " | ".join(f"{x[i]:.{LABELS[n][1]}f}" for i, n in enumerate(names))
        line = (f"| {r['label']} | {xs} | {r['cost_usd']:.0f} | {r['tw']:.2f} | "
                f"{round(h['success_rate'] * 41)}/41 | {f(h['lap_s'])} | {f(h['lap_energy_wh'])} | {f(r['laps_per_battery'], 1)} |")
        if a.mujoco:
            m = r["mujoco"]
            line += f" {m['laps']} | {f(m['lap_s'])} |"
        md.append(line)
    md += ["", "## Optimizer", "", "| setting | w_energy | w_cost | CMA-ES best J | random best J | best catalog J | baseline J | evaluations |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in res["settings"].items():
        n_eval = sum(len(h["evals"]) for h in s["cmaes_history"])
        md.append(f"| {name} | {s['weights']['energy']} | {s['weights']['cost']} | {s['cmaes_best']['J']:.3f} | "
                  f"{s.get('random_best', {}).get('J', float('nan')):.3f} | {min(s['catalog_J']):.3f} | {s['baseline_J']:.3f} | {n_eval} |")
    (out / "README.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    figures(res, out, cat_x)


def figures(res, out, cat_x):
    names = list(res["settings"])
    fig, ax = plt.subplots(1, len(names), figsize=(3.2 * len(names), 2.8), sharey=False)
    ax = np.atleast_1d(ax)
    for a_, name in zip(ax, names):
        s = res["settings"][name]
        ev = np.cumsum([len(h["evals"]) for h in s["cmaes_history"]])
        a_.plot(ev, [h["best_J"] for h in s["cmaes_history"]], color=COLORS[name], lw=2, label="CMA-ES")
        if "random_curve" in s:
            a_.plot(np.arange(1, len(s["random_curve"]) + 1), s["random_curve"], color=MUTED, lw=1.5, ls="--", label="random search")
        a_.axhline(min(s["catalog_J"]), color=INK, lw=0.8, ls=":", label="best catalog design")
        a_.axhline(s["baseline_J"], color="#c0392b", lw=0.8, ls=":", label="fixed baseline")
        top = max(s["baseline_J"], min(s["catalog_J"])) * 1.08
        a_.set_ylim(s["cmaes_best"]["J"] * 0.97, top)
        a_.set_title(name, loc="left", color=INK); a_.set_xlabel("design evaluations"); a_.grid(axis="y", color=GRID)
    ax[0].set_ylabel("best objective J (lower is better)"); ax[-1].legend(frameon=False, fontsize=7)
    plt.tight_layout(); plt.savefig(out / "convergence.png", dpi=150); plt.close()

    # trade-off: every feasible evaluated design that flew, lap time vs cost and vs energy
    pts = [e for s in res["settings"].values() for h in s["cmaes_history"] for e in h["evals"]
           if e.get("lap_s") is not None and e.get("success_rate", 0) >= res["args"]["min_success"]]
    pts += [e for s in res["settings"].values() for e in [s.get("random_best")] if e and e.get("lap_s")]
    L = np.array([p["lap_s"] for p in pts]); Cc = np.array([p["cost_usd"] for p in pts]); W = np.array([p["lap_energy_wh"] for p in pts])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a_, X, xl in ((ax[0], Cc, "parts cost [$]"), (ax[1], W, "energy per lap [Wh]")):
        ib = list(res.get("design_names", DS.NAMES)).index("battery_wh")
        bw = np.array([p["x"][ib] for p in pts])
        grey = matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#c9c8c2", "#1f1f1e"])
        sc = a_.scatter(X, L, c=bw, cmap=grey, vmin=float(res["lo"][ib]), vmax=float(res["hi"][ib]), s=12, alpha=0.8,
                        edgecolors="none")
        cat_ok = [r for r in res["catalog"] if r.get("lap_s") is not None]
        Xc = [r["cost_usd"] if a_ is ax[0] else r["lap_energy_wh"] for r in cat_ok]
        a_.scatter(Xc, [r["lap_s"] for r in cat_ok], marker="s", s=28, facecolors="none", edgecolors=INK, label="catalog designs (RL)")
        for name, s in res["settings"].items():
            b = s["cmaes_best"]
            if b.get("lap_s"):
                a_.scatter(b["cost_usd"] if a_ is ax[0] else b["lap_energy_wh"], b["lap_s"], marker="*", s=180,
                           color=COLORS[name], edgecolors="white", linewidths=0.8, zorder=5, label=f"optimum: {name}")
        a_.set_xlabel(xl); a_.grid(color=GRID); a_.set_axisbelow(True)
    ax[0].set_ylabel("lap time [s] (RL policy)")
    fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01).set_label("battery [Wh]")
    ax[0].set_title("Every design the optimizer flew (shade = battery Wh)", loc="left", color=INK)
    ax[1].legend(frameon=False, fontsize=7, loc="upper right")
    plt.savefig(out / "tradeoffs.png", dpi=150, bbox_inches="tight"); plt.close()

    # optimal design vectors, normalized to the search box
    fig, a_ = plt.subplots(figsize=(6, 3))
    lo, hi = np.array(res["lo"]), np.array(res["hi"])
    names = list(res.get("design_names", DS.NAMES))
    labels = [LABELS[k][0] for k in names]
    n = len(names)
    a_.plot(range(n), (cat_x[6] - lo) / (hi - lo), "o--", color="#c0392b", label="fixed baseline")
    for name, s in res["settings"].items():
        a_.plot(range(n), (np.array(s["cmaes_best"]["x"]) - lo) / (hi - lo), "o-", color=COLORS[name], label=name, lw=2)
    a_.set_xticks(range(n),[f"{l}\n[{lo[i]:g}–{hi[i]:g}]" for i, l in enumerate(labels)])
    a_.set_ylabel("position in search range"); a_.set_ylim(-0.05, 1.05); a_.grid(axis="y", color=GRID)
    a_.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    plt.tight_layout(); plt.savefig(out / "designs.png", dpi=150); plt.close()
    print("wrote figures in", out)


if __name__ == "__main__":
    main()
