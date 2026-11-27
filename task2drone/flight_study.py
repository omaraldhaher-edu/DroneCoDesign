"""Live MuJoCo catalog/budget/track studies: python -m task2drone.flight_study."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from .adapters.mujoco import BACKEND, FIDELITY, MujocoTaskEvaluator, RaceSettings, race_mission
from .bench import bench_catalog, bench_manifest
from .benchmark import benchmark, number_label
from .feasibility import static_violations
from .models import CandidateDesign
from .optimize import write_json
from .replay import save_winner
from .search import OptimizationRun, SearchConfig
from .tracks import PROFILES, track_profile

BASELINE = CandidateDesign("emax_2207_1700_hq5543", "tattu_1050_6s", "estimated_5in")


def _trial_summary(trial) -> dict | None:
    if trial is None:
        return None
    vehicle = trial.vehicle
    return {
        "candidate": trial.candidate.to_dict(), "feasible": trial.feasible,
        "time_s": trial.objective_value("time_s"), "energy_wh": trial.objective_value("energy_wh"),
        "mass_kg": vehicle.total_mass_kg, "cost_usd": vehicle.cost_usd,
        "thrust_to_weight": vehicle.total_max_thrust_n / (vehicle.total_mass_kg * 9.80665),
        "conservative_diameter_m": 2 * vehicle.arm_length_m + vehicle.propeller_diameter_m,
        "failure_codes": [r.failure_code for r in trial.results],
    }


def run_study(
    output: Path, *, environments: tuple[str, ...] = ("open_figure8_v1", "technical_figure8_v1", "restricted_figure8_v1"),
    budgets_usd: tuple[float, ...] = (210., 240., 300.), payloads_kg: tuple[float, ...] = (0.,),
    optimizer_seeds: tuple[int, ...] = (0, 7), max_evaluations: int = 8,
    settings: RaceSettings = RaceSettings(4., 12., 2.),
    evaluator_factory=MujocoTaskEvaluator, save_replays: bool = True,
) -> dict:
    """Every search starts empty; full oracle and baseline flights billed separately.

    Exhaustive is deterministic, so run that ordering once and evolutionary at
    each optimizer seed. Evaluator seeds stay (0,), since physics is deterministic.
    `evaluator_factory` exists for tests; default is always live MuJoCo.
    """
    output = Path(output)
    if output.exists():
        raise ValueError(f"output directory already exists: {output}")
    for name, values in (("environments", environments), ("payloads_kg", payloads_kg),
                         ("budgets_usd", budgets_usd), ("optimizer_seeds", optimizer_seeds)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"{name} must be nonempty and unique")
    settings.__post_init__()
    # Validate all conditions, budgets and search seeds before any physics/files.
    for environment in environments:
        track_profile(environment)
        for payload in payloads_kg:
            for budget in budgets_usd:
                race_mission(environment_id=environment, payload_mass_kg=payload, max_cost_usd=budget)
    for seed in optimizer_seeds:
        SearchConfig(optimizer_seed=seed)
    if type(max_evaluations) is not int or max_evaluations < 1:
        raise ValueError("max_evaluations must be a positive integer")
    catalog = bench_catalog()
    output.mkdir(parents=True)
    write_json(output / "catalog_sources.json", bench_manifest())
    report = {
        "catalog": catalog.to_dict(), "backend": BACKEND, "fidelity": FIDELITY,
        "inner_loop_settings": settings.to_dict(), "max_evaluations_per_search": max_evaluations,
        "optimizer_seeds": list(optimizer_seeds), "evaluation_seeds": [0],
        "evaluation_policy": "Live evaluations; independent empty search caches; full oracle and fixed-hardware baseline billed separately. One exhaustive ordering; evolutionary repeated by optimizer seed.",
        "validation_policy": "Deterministic, undisturbed simulator. Winner replay checks reproducibility, not robustness. Finite catalog and finite reference-pace grid only.",
        "conditions": [], "runs": [], "total_backend_evaluations": 0,
        "physics_rollouts": 0, "replay_validation_rollouts": 0,
    }
    for environment in environments:
        for payload in payloads_kg:
            label = f"{environment}_payload_{number_label(payload)}"
            location = output / label
            evaluator = evaluator_factory()
            print(f"Starting {label}: budgets {budgets_usd}, {settings.paces} reference paces", flush=True)
            result, runs = benchmark(
                catalog, race_mission(environment_id=environment, payload_mass_kg=payload), evaluator,
                methods=("exhaustive", "evolutionary"), optimizer_seeds=optimizer_seeds,
                budgets_usd=budgets_usd, max_evaluations=max_evaluations,
                config=SearchConfig(population_size=4), baseline=BASELINE,
                backend=BACKEND, fidelity=FIDELITY, inner_loop_settings=settings.to_dict(),
                output=location, oracle=True, repeat_exhaustive=False,
            )
            report["total_backend_evaluations"] += result["total_backend_evaluations"]
            report["physics_rollouts"] += getattr(evaluator, "physics_rollouts", 0)
            for entry in result["runs"]:
                oracle = next(row for row in result["oracles"] if row["budget_usd"] == entry["budget_usd"])
                report["runs"].append({"environment_id": environment, "payload_mass_kg": payload,
                                       "oracle_infeasibility_proven": oracle["infeasibility_proven"], **entry})
            for budget in budgets_usd:
                folder = location / f"budget_{number_label(budget)}"
                oracle = OptimizationRun.from_json((folder / "oracle.json").read_text())
                eligible = [trial for trial in oracle.trials if trial.vehicle is not None
                            and not any(g > 0 for g in static_violations(trial.vehicle, trial.requests[0].mission).values())]
                maximum_twr = max(eligible, key=lambda trial: trial.vehicle.total_max_thrust_n / trial.vehicle.total_mass_kg,
                                  default=None)
                energy_best = min((trial for trial in oracle.trials if trial.feasible),
                                  key=lambda trial: trial.objective_value("energy_wh"), default=None)
                condition = {
                    "environment_id": environment, "payload_mass_kg": payload, "budget_usd": budget,
                    "oracle_optimality_proven": oracle.optimality_proven,
                    "oracle_infeasibility_proven": oracle.infeasibility_proven,
                    "oracle_backend_evaluations": oracle.backend_evaluations,
                    "best": _trial_summary(oracle.best), "max_twr_baseline": _trial_summary(maximum_twr),
                    "lowest_energy_observed": _trial_summary(energy_best),
                    "fixed_hardware": next(row for row in result["baselines"] if row["budget_usd"] == budget),
                    "best_flight": None,
                }
                if save_replays and oracle.best:
                    condition["best_flight"] = str(save_winner(oracle.best, folder).resolve())
                    report["replay_validation_rollouts"] += 1
                report["conditions"].append(condition)
                print(json.dumps({key: condition[key] for key in ("environment_id", "payload_mass_kg", "budget_usd", "best")}), flush=True)
            # Persist after every condition; a stopped study leaves usable evidence.
            write_json(output / "study.json", report)
    columns = ["environment_id", "payload_mass_kg", "budget_usd", "method", "optimizer_seed",
               "backend_evaluations", "cache_hits", "best_objective", "oracle_objective", "absolute_gap_to_oracle",
               "baseline_objective", "improvement_over_fixed_fraction", "optimality_proven", "stop_reason",
               "oracle_incumbent_objective", "oracle_optimality_proven", "oracle_infeasibility_proven"]
    with (output / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["runs"])
    return report


def plot_study(report: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = sorted({(row["environment_id"], row["payload_mass_kg"]) for row in report["conditions"]})
    columns = min(len(groups), 3) if len(groups) <= 3 else 2
    rows_count = math.ceil(len(groups) / columns)
    fig, axes = plt.subplots(rows_count, columns, figsize=(5.8 * columns, 4.8 * rows_count), squeeze=False)
    for ax, (environment, payload) in zip(axes.flat, groups):
        conditions = sorted((row for row in report["conditions"] if (row["environment_id"], row["payload_mass_kg"]) == (environment, payload)),
                            key=lambda row: row["budget_usd"])
        for key, label, marker in (("best", "Enumeration reference", "o"), ("max_twr_baseline", "Maximum T/W hardware", "x")):
            points = [(row["budget_usd"], row[key]["time_s"] if row[key] and row[key]["time_s"] is not None else float("nan"))
                      for row in conditions]
            ax.plot(*zip(*points), marker=marker, label=label)
        for seed in report["optimizer_seeds"]:
            rows = sorted((row for row in report["runs"] if row["environment_id"] == environment
                           and row["payload_mass_kg"] == payload and row["method"] == "evolutionary"
                           and row["optimizer_seed"] == seed), key=lambda row: row["budget_usd"])
            ax.plot([row["budget_usd"] for row in rows],
                    [row["best_objective"] if row["best_objective"] is not None else float("nan") for row in rows],
                    "--", marker=".", label=f"Evolutionary seed {seed}")
        rows = sorted((row for row in report["runs"] if row["environment_id"] == environment
                       and row["payload_mass_kg"] == payload and row["method"] == "exhaustive"),
                      key=lambda row: row["budget_usd"])
        ax.plot([row["budget_usd"] for row in rows],
                [row["best_objective"] if row["best_objective"] is not None else float("nan") for row in rows],
                ":", marker="s", label=f"Exhaustive ({report['max_evaluations_per_search']}-call cap)")
        ax.set(title=f"{environment.replace('_figure8_v1', '')}\npayload {payload:g} kg",
               xlabel="Hardware budget (USD)", ylabel="Measured lap time (s)")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)
    fig.suptitle(f"Bench-informed MuJoCo study · {report['max_evaluations_per_search']} calls per search · finite pace grid")
    fig.text(.5, .01, "Panels use different y scales; technical/restricted differences are milliseconds. Coarse pace grid; see finalist sensitivity in report.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, 1))
    for ext in ("png", "svg"):
        fig.savefig(Path(output) / f"comparison.{ext}", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", nargs="+", choices=tuple(PROFILES), default=["open_figure8_v1", "technical_figure8_v1", "restricted_figure8_v1"])
    parser.add_argument("--budgets-usd", nargs="+", type=float, default=[210., 240., 300.])
    parser.add_argument("--payloads-kg", nargs="+", type=float, default=[0.])
    parser.add_argument("--optimizer-seeds", nargs="+", type=int, default=[0, 7])
    parser.add_argument("--max-evaluations", type=int, default=8)
    parser.add_argument("--min-lap-time-s", type=float, default=4.)
    parser.add_argument("--max-lap-time-s", type=float, default=12.)
    parser.add_argument("--lap-time-step-s", type=float, default=2.)
    parser.add_argument("--output", type=Path, default=Path("runs/bench_track_study"))
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--no-replays", action="store_true")
    args = parser.parse_args()
    try:
        report = run_study(args.output, environments=tuple(args.tracks), budgets_usd=tuple(args.budgets_usd),
                           payloads_kg=tuple(args.payloads_kg), optimizer_seeds=tuple(args.optimizer_seeds),
                           max_evaluations=args.max_evaluations,
                           settings=RaceSettings(args.min_lap_time_s, args.max_lap_time_s, args.lap_time_step_s),
                           save_replays=not args.no_replays)
        if args.plots:
            plot_study(report, args.output)
        print(f"Artifacts: {args.output.resolve()}; physics rollouts: {report['physics_rollouts']}; replay checks: {report['replay_validation_rollouts']}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
