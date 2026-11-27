"""Headless optimizer CLI: python -m task2drone.optimize --help."""

import argparse
import json
from importlib import import_module
from pathlib import Path

from .catalog import SyntheticCatalog, study_catalog, synthetic_catalog
from .evaluation import EvaluationCache, EvaluationService
from .evaluator import TaskEvaluator
from .models import MissionSpec
from .search import SearchConfig, optimize, pareto_front


def add_problem_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--catalog", choices=("tiny", "study"), default="study")
    parser.add_argument("--catalog-json", type=Path, help="custom catalog using the documented JSON schema")
    parser.add_argument("--mission", type=Path, help="MissionSpec JSON; overrides default racing mission")
    parser.add_argument("--cost-budget-usd", type=float, default=500.0)
    parser.add_argument("--path-length-m", type=float, default=1000.0)
    parser.add_argument("--max-time-s", type=float, default=180.0)
    parser.add_argument("--max-evaluations", type=int, default=20, help="uncached backend calls; includes all evaluation seeds")
    parser.add_argument("--evaluation-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--objective", choices=("time_s", "energy_wh", "cost_usd"), default="time_s")
    parser.add_argument("--population-size", type=int, default=12)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--mutation-rate", type=float, default=0.25)
    parser.add_argument("--speed-scale", type=float, default=1.0)
    parser.add_argument("--evaluator", default="task2drone.mock:MockTaskEvaluator", help="module:factory returning a TaskEvaluator")
    parser.add_argument("--backend", default="mock-v1", help="versioned backend identity; change when implementation changes")
    parser.add_argument("--fidelity", default="synthetic")
    parser.add_argument("--settings-json", type=Path, help="inner-loop settings object; overrides --speed-scale")


def load_evaluator(spec: str) -> TaskEvaluator:
    if ":" not in spec:
        raise ValueError("evaluator must be module:factory")
    module, factory = spec.split(":", 1)
    try:
        evaluator = getattr(import_module(module), factory)()
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"cannot load evaluator {spec}: {exc}") from exc
    if not isinstance(evaluator, TaskEvaluator):
        raise ValueError("evaluator factory must return an object with evaluate(request)")
    return evaluator


def load_settings(args) -> dict:
    settings = json.loads(args.settings_json.read_text()) if args.settings_json else {"speed_scale": args.speed_scale}
    if type(settings) is not dict:
        raise ValueError("inner-loop settings must be a JSON object")
    return settings


def load_problem(args) -> tuple[SyntheticCatalog, MissionSpec]:
    catalog = (SyntheticCatalog.from_json(args.catalog_json.read_text()) if args.catalog_json
               else study_catalog() if args.catalog == "study" else synthetic_catalog())
    mission = (MissionSpec.from_json(args.mission.read_text()) if args.mission else MissionSpec(
        "racing", "synthetic_course_v1", path_length_m=args.path_length_m,
        max_time_s=args.max_time_s, max_cost_usd=args.cost_budget_usd,
    ))
    return catalog, mission


def configuration(args, method: str, seed: int) -> SearchConfig:
    return SearchConfig(method=method, optimizer_seed=seed, objective=args.objective,
                        population_size=args.population_size, max_generations=args.generations,
                        mutation_rate=args.mutation_rate)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_problem_arguments(parser)
    parser.add_argument("--method", choices=("exhaustive", "random", "evolutionary"), default="evolutionary")
    parser.add_argument("--optimizer-seed", type=int, default=0)
    parser.add_argument("--cache", type=Path, help="optional persistent full-request JSONL cache")
    parser.add_argument("--output", type=Path, default=Path("runs/optimization"))
    args = parser.parse_args()
    try:
        catalog, mission = load_problem(args)
        config = configuration(args, args.method, args.optimizer_seed)
        if args.output.exists():
            raise ValueError(f"output directory already exists: {args.output}; choose a new run directory")
        service = EvaluationService(
            catalog, mission, load_evaluator(args.evaluator), max_evaluations=args.max_evaluations,
            evaluation_seeds=tuple(args.evaluation_seeds),
            backend=args.backend, fidelity=args.fidelity, inner_loop_settings=load_settings(args),
            cache=EvaluationCache(args.cache), log_path=args.output / "trials.jsonl",
        )
        run = optimize(service, config)
        write_json(args.output / "run.json", run.to_dict())
        write_json(args.output / "summary.json", run.summary())
        write_json(args.output / "problem.json", {
            "catalog": catalog.to_dict(), "mission": mission.to_dict(),
            "evaluation_seeds": args.evaluation_seeds, "max_evaluations": args.max_evaluations,
            "backend": service.backend, "fidelity": service.fidelity,
            "inner_loop_settings": service.settings,
        })
        write_json(args.output / "pareto.json", {
            "objectives": ["time_s", "energy_wh", "cost_usd"], "scope": "visited_feasible_designs",
            "designs": [trial.to_dict() for trial in pareto_front(run.trials, ("time_s", "energy_wh", "cost_usd"))],
        })
        print(json.dumps(run.summary(), indent=2, sort_keys=True, allow_nan=False))
        print(f"Run artifacts: {args.output}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
