"""Day-3 comparison: RL vs. the teammates' tuned controller, per design.

    python -m rl.compare RUN_DIR [RUN_DIR ...] [--noise-floor-s 0.05] [--out docs/rl_inner_loop/results]

Each RUN_DIR must contain eval_best.json from `rl.evaluate --holdout` (several runs = seeds of
the same experiment; per-design lap times are averaged and the seed spread reported).
Writes a markdown table and comparison JSON (and a PNG if matplotlib is available).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rl.env import CELL_PATH


def short_name(design_id: str) -> str:
    """'emax_2207_1900_dal5046|tattu_1300_6s|estimated_5in' -> '2207 1900KV / DAL5046 · 1300 mAh · 5in'.
    (Raw ids contain '|', which breaks markdown tables.)"""
    try:
        motor, batt, frame = design_id.split("|")
        _, stator, kv, prop = motor.split("_")
        return f"{stator} {kv}KV / {prop.upper()} · {batt.split('_')[1]} mAh · {frame.split('_')[-1]}"
    except ValueError:
        return design_id.replace("|", "/")


def rankdata(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):                       # average ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rankdata(np.asarray(a, float)), rankdata(np.asarray(b, float))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--noise-floor-s", type=float, default=None,
                    help="seed-to-seed lap-time std from the M1 seed sweep; gaps below 2x are called ties")
    ap.add_argument("--out", default="docs/rl_inner_loop/results")
    a = ap.parse_args()
    raw = json.loads(Path(CELL_PATH).read_text())
    evals = [json.loads((Path(r) / "eval_best.json").read_text()) for r in a.runs]
    ranks = sorted({row["rank"] for e in evals for row in e["nominal"]})

    tuned_hold = {h["rank"]: h for h in raw["tuned_holdout_summary"] if h.get("pace") == "trained"}
    rows = []
    for r in ranks:
        d = raw["designs"][r - 1]
        laps = [row["lap_time_s"] for e in evals for row in e["nominal"] if row["rank"] == r and row["success"]]
        hold = [e["holdout_by_rank"].get(str(r)) or e["holdout_by_rank"].get(r) for e in evals if "holdout_by_rank" in e]
        hold = [h for h in hold if h]
        rows.append({
            "rank_tuned": r, "id": d["id"], "tw": d["thrust_to_weight"], "mass": d["mass_kg"], "clearance": d["clearance_m"],
            "tuned_nominal_s": d["tuned"]["nominal_lap_time_s"],
            "rl_nominal_s": float(np.mean(laps)) if len(laps) == len(evals) else None,
            "rl_nominal_seed_sd": float(np.std(laps)) if len(laps) > 1 else None,
            "rl_nominal_success": f"{len(laps)}/{len(evals)}",
            # lap time from only the seeds that completed (shown separately; excluded from rankings)
            "rl_nominal_partial_s": float(np.mean(laps)) if 0 < len(laps) < len(evals) else None,
            "rl_holdout_success": f"{sum(h['successes'] for h in hold)}/{sum(h['trials'] for h in hold)}" if hold else None,
            "rl_holdout_median_s": float(np.median([h["median_lap_s"] for h in hold if h["median_lap_s"]])) if any(h["median_lap_s"] for h in hold) else None,
            "tuned_holdout_success": f"{tuned_hold[r]['successes']}/{tuned_hold[r]['trials']}" if r in tuned_hold else None,
        })
    ok = [x for x in rows if x["rl_nominal_s"] is not None]
    rho = spearman([x["tuned_nominal_s"] for x in ok], [x["rl_nominal_s"] for x in ok]) if len(ok) > 2 else None
    rl_order = sorted(ok, key=lambda x: x["rl_nominal_s"])
    for i, x in enumerate(rl_order, 1):
        x["rank_rl"] = i
    best_rl, best_tuned = (rl_order[0] if rl_order else None), min(rows, key=lambda x: x["tuned_nominal_s"])
    ties = []
    if a.noise_floor_s and rl_order:
        ties = [x["rank_tuned"] for x in rl_order if x["rl_nominal_s"] - rl_order[0]["rl_nominal_s"] < 2 * a.noise_floor_s]
    tw_rho_rl = spearman([x["tw"] for x in ok], [x["rl_nominal_s"] for x in ok]) if len(ok) > 2 else None
    tw_rho_tuned = spearman([x["tw"] for x in rows], [x["tuned_nominal_s"] for x in rows])
    summary = {"runs": a.runs, "n_designs": len(rows), "n_rl_success_all_seeds": len(ok),
               "spearman_tuned_vs_rl": rho, "spearman_tw_vs_lap_rl": tw_rho_rl, "spearman_tw_vs_lap_tuned": tw_rho_tuned,
               "best_tuned": best_tuned["id"], "best_rl": best_rl["id"] if best_rl else None,
               "rl_ties_with_best": ties, "noise_floor_s": a.noise_floor_s, "rows": rows}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(summary, indent=1))
    md = ["Design-level comparison: the teammates' tuned cascaded controller vs the RL policy.",
          "",
          "- **tuned rank**: the design's position when the tuned controller sorts all 20 designs by nominal lap time "
          "(1 = fastest). Used as the design's fixed ID throughout.",
          "- **RL rank**: the same designs re-sorted by RL nominal lap time (only designs every RL seed completes).",
          "- **design**: motor stator size and KV / propeller · battery capacity (all 6S) · frame size.",
          "- **RL lap**: mean over seeds ± seed std. **RL seeds ok**: seeds whose nominal lap completed. "
          "**RL lap, some seeds only**: for designs not every seed completes, the mean over the seeds that did; "
          "these designs are unreliable and are excluded from the RL rank and the correlations. "
          "**held-out**: laps completed over the teammates' 40 held-out scenarios (summed over seeds for RL).",
          "",
          "| tuned rank | RL rank | design | T/W | tuned lap [s] | RL lap [s] | RL lap, some seeds only [s] | RL seeds ok | RL held-out | tuned held-out |",
          "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for x in sorted(rows, key=lambda x: x.get("rank_rl", 99)):
        f = lambda v, p=3: "—" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))
        sd = f" ± {x['rl_nominal_seed_sd']:.3f}" if x["rl_nominal_seed_sd"] else ""
        md.append(f"| {x['rank_tuned']} | {x.get('rank_rl', '—')} | {short_name(x['id'])} | {x['tw']:.2f} | {f(x['tuned_nominal_s'])} | "
                  f"{f(x['rl_nominal_s'])}{sd} | {f(x['rl_nominal_partial_s'])} | {x['rl_nominal_success']} | {f(x['rl_holdout_success'])} | {f(x['tuned_holdout_success'])} |")
    md += ["", f"- Spearman ρ (tuned vs RL lap time over designs both complete): **{rho if rho is None else round(rho, 3)}**",
           f"- Spearman ρ (T/W vs lap time): tuned {tw_rho_tuned:.3f}, RL {tw_rho_rl if tw_rho_rl is None else round(tw_rho_rl, 3)}",
           f"- Best tuned: {short_name(best_tuned['id'])} (tuned rank {best_tuned['rank_tuned']}); best RL: {short_name(best_rl['id']) + ' (tuned rank ' + str(best_rl['rank_tuned']) + ')' if best_rl else '—'}; within 2× noise floor of RL best (tuned ranks): {ties or 'n/a'}"]
    (out / "comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].scatter([x["tuned_nominal_s"] for x in ok], [x["rl_nominal_s"] for x in ok])
        for x in ok:
            ax[0].annotate(str(x["rank_tuned"]), (x["tuned_nominal_s"], x["rl_nominal_s"]), fontsize=7)
        lim = [min(x["rl_nominal_s"] for x in ok) * .9, max(x["tuned_nominal_s"] for x in ok) * 1.05] if ok else [0, 1]
        ax[0].plot(lim, lim, "k--", lw=.8); ax[0].set_xlabel("tuned controller lap [s]"); ax[0].set_ylabel("RL lap [s]")
        ax[0].set_title(f"Nominal lap per design (labels = tuned rank), ρ={rho if rho is None else round(rho, 2)}")
        ax[1].scatter([x["tw"] for x in rows], [x["tuned_nominal_s"] for x in rows], label="tuned")
        ax[1].scatter([x["tw"] for x in ok], [x["rl_nominal_s"] for x in ok], label="RL")
        ax[1].set_xlabel("thrust-to-weight"); ax[1].set_ylabel("lap [s]"); ax[1].legend(); ax[1].set_title("Does thrust margin buy lap time?")
        plt.tight_layout(); fig.savefig(out / "comparison.png", dpi=150)
        print("wrote", out / "comparison.png")
    except ImportError:
        pass
    print("wrote", out / "comparison.md")


if __name__ == "__main__":
    main()
