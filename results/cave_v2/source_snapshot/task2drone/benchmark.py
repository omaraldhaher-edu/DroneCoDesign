"""Fair seeded comparisons and hardware-budget sweeps through one evaluator."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean, pstdev

from .catalog import SyntheticCatalog
from .evaluation import EvaluationService
from .evaluator import TaskEvaluator
from .models import CandidateDesign, MissionSpec
from .optimize import add_problem_arguments, configuration, load_evaluator, load_problem, load_settings, write_json
from .search import DesignSpace, OptimizationRun, SearchConfig, optimize, pareto_front


def number_label(value: float) -> str:
    """Lossless float label, retaining familiar integer experiment paths."""
    value = float(value)
    return str(int(value)) if value.is_integer() else repr(value)


def benchmark(
    catalog: SyntheticCatalog, mission: MissionSpec, evaluator: TaskEvaluator,
    *, methods: tuple[str, ...] = ("exhaustive", "random", "evolutionary"),
    optimizer_seeds: tuple[int, ...] = (0, 1, 2), evaluation_seeds: tuple[int, ...] = (0,),
    budgets_usd: tuple[float, ...] = (300.0, 400.0, 500.0), max_evaluations: int = 20,
    config: SearchConfig = SearchConfig(),
    baseline: CandidateDesign = CandidateDesign("pair_eco", "battery_4s", "frame_small"),
    inner_loop_settings: dict[str, float | str | bool] | None = None,
    backend: str = "mock-v1", fidelity: str = "synthetic",
    output: Path | None = None, oracle: bool = False,
    validation_seeds: tuple[int, ...] = (),
    repeat_exhaustive: bool = True,
) -> tuple[dict, list[tuple[float, OptimizationRun]]]:
    """Independent caches and equal call budgets; oracle/baseline charged separately.

    The fixed vehicle gets the same evaluator/settings/seed set as each search.
    A real simulator may optimize behavior internally for BOTH arms of comparison.
    """
    if not methods or len(set(methods)) != len(methods):
        raise ValueError("methods must be nonempty and unique")
    if not optimizer_seeds or len(set(optimizer_seeds)) != len(optimizer_seeds):
        raise ValueError("optimizer_seeds must be nonempty and unique")
    if not budgets_usd or len(set(budgets_usd)) != len(budgets_usd):
        raise ValueError("budgets_usd must be nonempty and unique")
    if len(set(validation_seeds)) != len(validation_seeds) or set(validation_seeds) & set(evaluation_seeds):
        raise ValueError("validation seeds must be unique and disjoint from evaluation seeds")
    if any(type(seed) is not int or seed < 0 for seed in validation_seeds):
        raise ValueError("validation seeds must be nonnegative integers")
    if output is not None:
        output = Path(output)
        if output.exists():
            raise ValueError(f"output directory already exists: {output}")
    # Validate the entire requested experiment before expensive evaluations.
    configs = [replace(config, method=method, optimizer_seed=seed)
               for method in methods for seed in optimizer_seeds
               if repeat_exhaustive or method != "exhaustive" or seed == optimizer_seeds[0]]
    missions = [replace(mission, max_cost_usd=budget) for budget in budgets_usd]
    space = DesignSpace(catalog)
    space.index(baseline)
    EvaluationService(catalog, mission, evaluator, max_evaluations=max_evaluations,
                      evaluation_seeds=evaluation_seeds)
    if max_evaluations < len(evaluation_seeds):
        raise ValueError("benchmark budget must fit at least one complete evaluation-seed batch")
    runs: list[tuple[float, OptimizationRun]] = []
    entries = []
    baselines = []
    oracles = []
    validation_calls = 0
    for current in missions:
        budget = current.max_cost_usd
        label = f"budget_{number_label(budget)}"

        def service(limit: int, log: Path | None = None) -> EvaluationService:
            return EvaluationService(catalog, current, evaluator, max_evaluations=limit,
                                     evaluation_seeds=evaluation_seeds, backend=backend, fidelity=fidelity,
                                     inner_loop_settings=inner_loop_settings, log_path=log)

        fixed = service(len(evaluation_seeds)).evaluate(baseline)
        baselines.append({"budget_usd": budget, "trial": fixed.to_dict(),
                          "objective": fixed.objective_value(config.objective)})

        def validate(candidate: CandidateDesign) -> dict | None:
            nonlocal validation_calls
            if not validation_seeds:
                return None
            validator = EvaluationService(
                catalog, current, evaluator, max_evaluations=len(validation_seeds),
                evaluation_seeds=validation_seeds, backend=backend, fidelity=fidelity,
                inner_loop_settings=inner_loop_settings,
            )
            trial = validator.evaluate(candidate)
            validation_calls += validator.backend_evaluations
            return {"trial": trial.to_dict(), "feasible": trial.feasible,
                    "objective": trial.objective_value(config.objective)}

        baselines[-1]["held_out_validation"] = validate(baseline)
        truth = None
        if oracle:
            oracle_service = service(space.size * len(evaluation_seeds))
            truth = optimize(oracle_service, replace(config, method="exhaustive", optimizer_seed=0))
            oracles.append({"budget_usd": budget, **truth.summary()})
            if output is not None:
                write_json(output / label / "oracle.json", truth.to_dict())
        for trial_config in configs:
            name = f"{trial_config.method}_seed_{trial_config.optimizer_seed}"
            location = output / label / name if output is not None else None
            run = optimize(service(max_evaluations, location / "trials.jsonl" if location else None), trial_config)
            runs.append((budget, run))
            summary = run.summary()
            best_value = summary["best_objective"]
            oracle_incumbent = truth.best.objective_value(config.objective) if truth and truth.best else None
            oracle_value = oracle_incumbent if truth and truth.optimality_proven else None
            baseline_value = fixed.objective_value(config.objective)
            summary.update({
                "budget_usd": budget, "baseline_objective": baseline_value,
                "oracle_objective": oracle_value,
                "oracle_incumbent_objective": oracle_incumbent,
                "oracle_optimality_proven": bool(truth and truth.optimality_proven),
                "oracle_infeasibility_proven": bool(truth and truth.infeasibility_proven),
                "absolute_gap_to_oracle": best_value - oracle_value
                if best_value is not None and oracle_value is not None else None,
                "improvement_over_fixed_fraction": (baseline_value - best_value) / baseline_value
                if best_value is not None and baseline_value is not None and baseline_value > 0 else None,
                "held_out_validation": validate(run.best.candidate) if run.best else None,
            })
            entries.append(summary)
            if location is not None:
                write_json(location / "run.json", run.to_dict())
                write_json(location / "summary.json", summary)
                write_json(location / "pareto.json", {
                    "objectives": ["time_s", "energy_wh", "cost_usd"],
                    "designs": [t.to_dict() for t in pareto_front(run.trials, ("time_s", "energy_wh", "cost_usd"))],
                })
    aggregates = []
    for budget in budgets_usd:
        for method in methods:
            group = [row for row in entries if row["budget_usd"] == budget and row["method"] == method]
            values = [row["best_objective"] for row in group if row["best_objective"] is not None]
            aggregates.append({
                "budget_usd": budget, "method": method, "runs": len(group),
                "runs_with_feasible": len(values),
                "best_objective_mean": mean(values) if values else None,
                "best_objective_std": pstdev(values) if values else None,
                "mean_backend_evaluations": mean(row["backend_evaluations"] for row in group),
            })
    result = {
        "schema_version": "1.0", "catalog": catalog.to_dict(), "mission_template": mission.to_dict(),
        "max_evaluations_per_search": max_evaluations, "evaluation_seeds": list(evaluation_seeds),
        "optimizer_seeds": list(optimizer_seeds), "budgets_usd": list(budgets_usd),
        "validation_seeds": list(validation_seeds), "validation_backend_evaluations": validation_calls,
        "backend": backend, "fidelity": fidelity, "inner_loop_settings": dict(inner_loop_settings or {}),
        "objective": config.objective, "search_config_template": config.to_dict(),
        "cache_policy": "independent empty cache for every search; baseline and oracle billed separately",
        "baselines": baselines, "oracles": oracles, "runs": entries, "aggregates": aggregates,
        "total_backend_evaluations": sum(run.backend_evaluations for _, run in runs)
        + sum(item["trial"]["backend_evaluations"] for item in baselines)
        + sum(item["backend_evaluations"] for item in oracles) + validation_calls,
    }
    if output is not None:
        write_json(output / "benchmark.json", result)
        write_tables(output, entries, runs)
    return result, runs


def write_tables(output: Path, entries: list[dict], runs: list[tuple[float, OptimizationRun]]) -> None:
    columns = ["budget_usd", "method", "optimizer_seed", "objective", "stop_reason",
               "candidate_trials", "backend_evaluations", "cache_hits", "feasibility_rate",
               "evaluations_to_first_feasible", "time_to_first_feasible_s", "wall_time_s",
               "best_objective", "oracle_objective", "oracle_incumbent_objective", "oracle_optimality_proven",
               "oracle_infeasibility_proven", "absolute_gap_to_oracle", "baseline_objective",
               "improvement_over_fixed_fraction"]
    with (output / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(entries)
    with (output / "convergence.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["budget_usd", "method", "optimizer_seed",
                                                   "candidate_trials", "backend_evaluations", "best_objective", "elapsed_s"])
        writer.writeheader()
        for budget, run in runs:
            writer.writerows({"budget_usd": budget, "method": run.config.method,
                              "optimizer_seed": run.config.optimizer_seed, **point.to_dict()}
                             for point in run.progress)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_problem_arguments(parser)
    parser.add_argument("--methods", nargs="+", choices=("exhaustive", "random", "evolutionary"),
                        default=["exhaustive", "random", "evolutionary"])
    parser.add_argument("--optimizer-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--budgets-usd", nargs="+", type=float, default=[300.0, 400.0, 500.0])
    parser.add_argument("--oracle", action="store_true", help="extra FULL enumeration per budget, billed separately")
    parser.add_argument("--validation-seeds", nargs="+", type=int, default=[], help="held-out finalist/baseline checks, billed separately")
    parser.add_argument("--baseline", nargs=3, metavar=("PAIR", "BATTERY", "FRAME"),
                        default=["pair_eco", "battery_4s", "frame_small"])
    parser.add_argument("--output", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--plots", action="store_true", help="create PNG/SVG plots; requires matplotlib")
    args = parser.parse_args()
    try:
        catalog, mission = load_problem(args)
        result, runs = benchmark(
            catalog, mission, load_evaluator(args.evaluator), methods=tuple(args.methods),
            optimizer_seeds=tuple(args.optimizer_seeds), evaluation_seeds=tuple(args.evaluation_seeds),
            budgets_usd=tuple(args.budgets_usd), max_evaluations=args.max_evaluations,
            config=configuration(args, "evolutionary", 0), baseline=CandidateDesign(*args.baseline),
            inner_loop_settings=load_settings(args), backend=args.backend, fidelity=args.fidelity,
            output=args.output, oracle=args.oracle, validation_seeds=tuple(args.validation_seeds),
        )
        if args.plots:
            from .reports import plot_benchmark
            plot_benchmark(result, runs, args.output)
        print(json.dumps({"aggregates": result["aggregates"],
                          "total_backend_evaluations": result["total_backend_evaluations"]}, indent=2))
        print(f"Benchmark artifacts: {args.output}")
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
