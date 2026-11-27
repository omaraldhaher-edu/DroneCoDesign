"""Full-catalog payload/opening maps: python -m task2drone.payload_gap --help."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import json
import math
from pathlib import Path

from .adapters.mujoco import BACKEND, FIDELITY, MujocoTaskEvaluator, RaceSettings, race_mission
from .adapters.tuned import BACKEND as TUNED_BACKEND, TunedTaskEvaluator
from .inner import InnerSettings
from .bench import bench_catalog, bench_manifest
from .benchmark import number_label
from .evaluation import EvaluationService
from .flight_study import _trial_summary
from .optimize import write_json
from .search import DesignSpace, OptimizationRun, SearchConfig, optimize
from .tracks import gap_environment_id
from .models import CandidateDesign
from .runtime import runtime_provenance

FIXED_HARDWARE = CandidateDesign("emax_2207_1900_dal5046", "tattu_1300_6s", "estimated_5in")


def summarize_cell(run: OptimizationRun, payload: float, gap: float, *,
                   physics_rollouts: int = 0, tolerance_s: float = .02) -> dict:
    """A proof is restricted to the catalog, evaluated inner protocol and model."""
    best = run.best
    status = ("feasible" if run.optimality_proven else "feasible_unproven") if best else (
        "infeasible" if run.infeasibility_proven else "unknown")
    failures, constraints = Counter(), Counter()
    for trial in run.trials:
        if trial.build_failure_code:
            failures[trial.build_failure_code] += 1
        for result in trial.results:
            if result.failure_code:
                failures[result.failure_code] += 1
            constraints.update(key for key, value in result.constraint_violations.items() if value > 0)
    feasible = [trial for trial in run.trials if trial.feasible]
    ordered = sorted(trial.objective_value("time_s") for trial in feasible)
    near = [trial.candidate.to_dict() for trial in feasible
            if trial.objective_value("time_s") <= best.objective_value("time_s") + tolerance_s] if best else []
    attempted_task = any(result.status != "infeasible" for trial in run.trials for result in trial.results)
    return {
        "payload_mass_kg": payload, "gap_width_m": gap,
        "environment_id": gap_environment_id(gap), "status": status,
        "no_success_reason": ("unknown_outcomes" if status == "unknown" else
                              "tested_flights_failed" if attempted_task else "static_limits_only") if not best else None,
        "enumeration_complete": run.enumeration_complete, "outcomes_known": run.outcomes_known,
        "optimality_proven": run.optimality_proven, "infeasibility_proven": run.infeasibility_proven,
        "candidate_count": len(run.trials), "feasible_count": len(feasible),
        "backend_evaluations": run.backend_evaluations, "cache_hits": run.cache_hits,
        "physics_rollouts": physics_rollouts, "best": _trial_summary(best),
        "near_optimal_count": len(near), "near_optimal_candidates": near,
        "gap_to_second_s": ordered[1] - ordered[0] if len(ordered) > 1 else None,
        "failure_counts": dict(sorted(failures.items())), "positive_constraint_counts": dict(sorted(constraints.items())),
    }


def _run_cell(payload, gap, output, budget, mass_limit, settings, tolerance, evaluator_factory):
    mission = replace(race_mission(max_cost_usd=budget, environment_id=gap_environment_id(gap),
                                   payload_mass_kg=payload), max_mass_kg=mass_limit)
    catalog = bench_catalog()
    evaluator = evaluator_factory()
    backend = TUNED_BACKEND if isinstance(settings, InnerSettings) else BACKEND
    service = EvaluationService(catalog, mission, evaluator, max_evaluations=DesignSpace(catalog).size,
                                backend=backend, fidelity=FIDELITY, inner_loop_settings=settings.to_dict(),
                                log_path=output / "trials.jsonl")
    run = optimize(service, SearchConfig(method="exhaustive"))
    write_json(output / "run.json", run.to_dict())
    cell = summarize_cell(run, payload, gap, physics_rollouts=getattr(evaluator, "physics_rollouts", 0),
                          tolerance_s=tolerance)
    cell["run_path"] = str((output / "run.json").resolve())
    cell["proof_scope"] = ("Completed bounded joint inner-search outputs; not global continuous feasibility/optimality"
                           if isinstance(settings, InnerSettings) else "Finite reference-pace grid, fixed controller")
    baseline = next(trial for trial in run.trials if trial.candidate == FIXED_HARDWARE)
    cell["fixed_hardware"] = _trial_summary(baseline)
    cell["baseline_policy"] = "Same full-cap evaluation from the exhaustive run; no extra or shared tuning"
    write_json(output / "baseline.json", baseline.to_dict())
    write_json(output / "cell.json", cell)
    return cell


def run_sweep(
    output: Path, *, payloads_kg: tuple[float, ...] = (0., .3, .6, .8, 1.),
    gaps_m: tuple[float, ...] = (.30, .35, .43, .50, .70),
    cost_budget_usd: float = 300., max_mass_kg: float = 1.5,
    settings: RaceSettings | InnerSettings = RaceSettings(6., 16., 2.), workers: int = 1,
    near_optimal_tolerance_s: float = .02, evaluator_factory=MujocoTaskEvaluator,
) -> dict:
    output = Path(output)
    if output.exists():
        raise ValueError(f"output directory already exists: {output}")
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("workers must be an integer from 1 to 16")
    if isinstance(settings, InnerSettings) and evaluator_factory is MujocoTaskEvaluator:
        evaluator_factory = TunedTaskEvaluator
    if workers > 1 and evaluator_factory not in (MujocoTaskEvaluator, TunedTaskEvaluator):
        raise ValueError("injected evaluators require workers=1")
    if isinstance(settings, InnerSettings) and settings.objective != "time_s":
        raise ValueError("payload/gap time maps require the time_s inner objective")
    if (type(near_optimal_tolerance_s) not in (int, float)
            or not math.isfinite(near_optimal_tolerance_s) or near_optimal_tolerance_s < 0):
        raise ValueError("near-optimal tolerance must be finite and nonnegative")
    settings.__post_init__()
    for name, values in (("payloads_kg", payloads_kg), ("gaps_m", gaps_m)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{name} must be nonempty and unique")
    for gap in gaps_m:
        environment = gap_environment_id(gap)
        for payload in payloads_kg:
            replace(race_mission(max_cost_usd=cost_budget_usd, environment_id=environment,
                                 payload_mass_kg=payload), max_mass_kg=max_mass_kg)
    output.mkdir(parents=True)
    catalog = bench_catalog()
    report = {
        "catalog": catalog.to_dict(), "backend": TUNED_BACKEND if isinstance(settings, InnerSettings) else BACKEND, "fidelity": FIDELITY,
        "payloads_kg": sorted(payloads_kg), "gaps_m": sorted(gaps_m),
        "cost_budget_usd": cost_budget_usd, "max_mass_kg": max_mass_kg,
        "inner_loop_settings": settings.to_dict(), "near_optimal_tolerance_s": near_optimal_tolerance_s,
        "inner_mode": "joint" if isinstance(settings, InnerSettings) else "fixed",
        "fixed_hardware": FIXED_HARDWARE.to_dict(),
        "execution_provenance": runtime_provenance(),
        "cache_policy": "Fresh independent evaluator/cache per cell; full enumeration; no cross-cell score reuse",
        "scope": ("Centered passive payload, technical figure-eight and one square opening. No success means no catalog design completed the evaluated bounded joint search under these limits; global continuous feasibility/optimality is unproven."
                  if isinstance(settings, InnerSettings) else
                  "Centered passive payload, technical figure-eight and one square opening. No success means no catalog design completes the tested controller/pace grid under these mission limits, not physical impossibility."),
        "execution_state": "running", "cells": [], "failed_cells": [],
        "billing_complete": False, "accounting_scope": "Completed cells only; calls inside failed cells are unknown; retain their raw logs",
        "backend_evaluations": 0, "physics_rollouts": 0,
    }
    write_json(output / "catalog_sources.json", bench_manifest())

    def persist():
        report["cells"].sort(key=lambda cell: (cell["payload_mass_kg"], cell["gap_width_m"]))
        report["backend_evaluations"] = sum(cell["backend_evaluations"] for cell in report["cells"])
        report["physics_rollouts"] = sum(cell["physics_rollouts"] for cell in report["cells"])
        write_json(output / "sweep.json", report)
        _write_cells(output, report["cells"])

    def record(cell):
        report["cells"].append(cell)
        persist()
        print(json.dumps({key: cell[key] for key in
                          ("payload_mass_kg", "gap_width_m", "status", "feasible_count", "best")}), flush=True)

    def record_error(job, exc):
        report["failed_cells"].append({"payload_mass_kg": job[0], "gap_width_m": job[1],
                                       "type": type(exc).__name__, "message": str(exc)})
        persist()

    jobs = [(payload, gap, output / f"payload_{number_label(payload)}_gap_{number_label(gap)}",
             cost_budget_usd, max_mass_kg, settings, near_optimal_tolerance_s, evaluator_factory)
            for payload in payloads_kg for gap in gaps_m]
    persist()
    try:
        if workers == 1:
            for job in jobs:
                try:
                    cell = _run_cell(*job)
                except Exception as exc:
                    record_error(job, exc)
                    raise
                record(cell)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                pending = {pool.submit(_run_cell, *job): job for job in jobs}
                errors = []
                for future in as_completed(pending):
                    try:
                        cell = future.result()
                    except Exception as exc:
                        record_error(pending[future], exc)
                        errors.append(exc)
                    else:
                        record(cell)
                if errors:
                    raise RuntimeError(f"{len(errors)} sweep cells failed; completed cells and cell errors are saved") from errors[0]
    except BaseException as exc:
        report["execution_state"] = "failed"
        report["execution_error"] = {"type": type(exc).__name__, "message": str(exc)}
        persist()
        raise
    report["execution_state"] = "complete"
    report["execution_provenance_end"] = runtime_provenance()
    report["source_files_changed_during_run"] = (report["execution_provenance"]["code_sha256"]
                                                   != report["execution_provenance_end"]["code_sha256"])
    report["billing_complete"] = True
    report["accounting_scope"] = "All cells; actual hardware requests and inner rollouts, excluding separate replay/rendering"
    persist()
    return report


def _write_cells(output: Path, cells: list[dict]) -> None:
    columns = ["payload_mass_kg", "gap_width_m", "status", "no_success_reason", "optimality_proven",
               "infeasibility_proven", "feasible_count", "near_optimal_count", "backend_evaluations", "physics_rollouts",
               "motor_prop", "battery", "frame", "time_s", "energy_wh", "mass_kg", "cost_usd", "failure_counts"]
    with (output / "cells.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for cell in cells:
            best = cell["best"] or {}
            parts = best.get("candidate", {})
            writer.writerow({**cell, **{key: best.get(key) for key in ("time_s", "energy_wh", "mass_kg", "cost_usd")},
                             "motor_prop": parts.get("propulsion_pair_id"), "battery": parts.get("battery_id"),
                             "frame": parts.get("frame_id"), "failure_counts": json.dumps(cell["failure_counts"], sort_keys=True)})


def plot_sweep(report: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch
    import numpy as np

    payloads, gaps = report["payloads_kg"], report["gaps_m"]
    cells = {(cell["payload_mass_kg"], cell["gap_width_m"]): cell for cell in report["cells"]}
    fig, axes = plt.subplots(2, 3, figsize=(15, 10.8))
    category_axes = (("propulsion_pairs", "propulsion_pair_id", "Best motor + tested prop"),
                     ("batteries", "battery_id", "Best battery"), ("frames", "frame_id", "Best frame"))
    source_path = Path(output) / "catalog_sources.json"
    data = json.loads(source_path.read_text()) if source_path.exists() else {}
    labels = {
        **{key: f"{part['motor'].replace('EMAX ECO II ', '')} / {part['prop']}" for key, part in data.get("propulsion_pairs", {}).items()},
        **{key: f"{part['capacity_ah'] * 1000:g} mAh 6S" for key, part in data.get("batteries", {}).items()},
        **{key: f"{part['arm_length_m'] * 1000:g} mm arm (estimated)" for key, part in data.get("frames_estimated", {}).items()},
    }
    shape = (len(payloads), len(gaps))
    for ax, (catalog_key, component_key, title) in zip(axes[0], category_axes):
        ids = sorted(report["catalog"][catalog_key])
        colors = ["#d1d5db", "#f9d77e"] + [plt.get_cmap("tab10")(index) for index in range(len(ids))]
        matrix = np.ones(shape)
        for i, payload in enumerate(payloads):
            for j, gap in enumerate(gaps):
                cell = cells.get((payload, gap))
                if cell and cell["best"]:
                    index = ids.index(cell["best"]["candidate"][component_key])
                    matrix[i, j] = index + 2
                    label = chr(65 + index) + ("*" if cell["near_optimal_count"] > 1 else "")
                    if cell["status"] != "feasible":
                        label += "?"
                else:
                    known_empty = cell and cell["status"] == "infeasible"
                    matrix[i, j] = 0 if known_empty else 1
                    label = "∅" if known_empty else "?"
                ax.text(j, i, label, ha="center", va="center", color="black", fontsize=11)
        ax.imshow(matrix, origin="lower", cmap=ListedColormap(colors),
                  norm=BoundaryNorm(np.arange(-.5, len(colors) + .5), len(colors)), aspect="auto")
        ax.set_title(title)
        ax.legend(handles=[Patch(facecolor=colors[index + 2], label=f"{chr(65 + index)}: {labels.get(key, key)}")
                           for index, key in enumerate(ids)], loc="upper center", bbox_to_anchor=(.5, -.19),
                  fontsize=8, frameon=False)

    times, counts, statuses = np.full(shape, np.nan), np.zeros(shape), np.full(shape, 2.)
    for i, payload in enumerate(payloads):
        for j, gap in enumerate(gaps):
            cell = cells.get((payload, gap))
            if not cell:
                continue
            counts[i, j] = cell["feasible_count"]
            if cell["best"]:
                times[i, j] = cell["best"]["time_s"]
            statuses[i, j] = (3 if cell["status"] == "feasible" else 2 if cell["status"] != "infeasible"
                              else 0 if cell["no_success_reason"] == "static_limits_only" else 1)
    for ax, matrix, title in ((axes[1, 0], times, "Best measured lap (s)"),
                              (axes[1, 1], counts, "Successful designs / 27")):
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#d1d5db")
        im = ax.imshow(matrix, origin="lower", aspect="auto", cmap=cmap)
        fig.colorbar(im, ax=ax, shrink=.8)
        ax.set_title(title)
        for i in range(shape[0]):
            for j in range(shape[1]):
                cell = cells.get((payloads[i], gaps[j]))
                label = (f"{matrix[i,j]:.3f}" if title.startswith("Best") else f"{matrix[i,j]:.0f}")
                if not np.isfinite(matrix[i,j]):
                    label = "∅" if cell and cell["status"] == "infeasible" else "?"
                elif not cell or cell["status"] in ("unknown", "feasible_unproven"):
                    label += "?"
                ax.text(j, i, label, ha="center", va="center", color="black", fontsize=9,
                        bbox={"facecolor": "white", "alpha": .65, "edgecolor": "none", "pad": 1})
    ax = axes[1, 2]
    ax.imshow(statuses, origin="lower", aspect="auto",
              cmap=ListedColormap(["#d1d5db", "#efb0ad", "#f9d77e", "#b5ddc3"]), vmin=-.5, vmax=3.5)
    status_labels = ("S", "F", "?", "OK")
    for i in range(shape[0]):
        for j in range(shape[1]):
            ax.text(j, i, status_labels[int(statuses[i,j])], ha="center", va="center")
    ax.set_title("Outcome: S static / F tested-flight failure")
    for ax in axes.flat:
        ax.set(xticks=range(len(gaps)), xticklabels=[number_label(gap) for gap in gaps],
               yticks=range(len(payloads)), yticklabels=[number_label(payload) for payload in payloads],
               xlabel="Square opening (m; sampled values)", ylabel="Centered payload (kg)")
    fig.suptitle(f"Payload / opening sweep · ${report['cost_budget_usd']:g} cost cap · {report['max_mass_kg']:g} kg takeoff-mass cap", fontsize=16)
    inner_scope = (f"bounded joint search ({report['inner_loop_settings']['rollout_budget']:g} proposals/build)"
                   if report.get("inner_mode") == "joint" else "fixed controller/pace grid")
    fig.text(.5, .025, f"∅ no success in catalog/{inner_scope} • ? unknown • * alternatives within {report['near_optimal_tolerance_s']*1000:g} ms (not confidence intervals)",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .055, 1, .96), h_pad=5)
    for extension in ("png", "svg"):
        fig.savefig(Path(output) / f"payload_gap.{extension}", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payloads-kg", type=float, nargs="+", default=[0., .3, .6, .8, 1.])
    parser.add_argument("--gaps-m", type=float, nargs="+", default=[.3, .35, .43, .5, .7])
    parser.add_argument("--cost-budget-usd", type=float, default=300.)
    parser.add_argument("--max-mass-kg", type=float, default=1.5)
    parser.add_argument("--inner-mode", choices=("fixed", "joint"), default="fixed")
    parser.add_argument("--inner-rollouts", type=int, default=32)
    parser.add_argument("--inner-optimizer-seed", type=int, default=0)
    parser.add_argument("--min-lap-time-s", type=float, help="default 6 for fixed mode, 3 for joint mode")
    parser.add_argument("--max-lap-time-s", type=float, default=16.)
    parser.add_argument("--lap-time-step-s", type=float, default=2.)
    parser.add_argument("--near-optimal-tolerance-s", type=float, default=.02)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("runs/payload_gap_sweep"))
    args = parser.parse_args()
    try:
        minimum = args.min_lap_time_s if args.min_lap_time_s is not None else (3. if args.inner_mode == "joint" else 6.)
        settings = (InnerSettings(rollout_budget=args.inner_rollouts, min_lap_time_s=minimum,
                                  max_lap_time_s=args.max_lap_time_s, optimizer_seed=args.inner_optimizer_seed)
                    if args.inner_mode == "joint" else RaceSettings(minimum, args.max_lap_time_s, args.lap_time_step_s))
        report = run_sweep(args.output, payloads_kg=tuple(args.payloads_kg), gaps_m=tuple(args.gaps_m),
                           cost_budget_usd=args.cost_budget_usd, max_mass_kg=args.max_mass_kg,
                           settings=settings,
                           workers=args.workers, near_optimal_tolerance_s=args.near_optimal_tolerance_s)
        if args.plots:
            plot_sweep(report, args.output)
        print(json.dumps({"cells": len(report["cells"]), "backend_evaluations": report["backend_evaluations"],
                          "physics_rollouts": report["physics_rollouts"], "output": str(args.output.resolve())}))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
