"""Search real MuJoCo gate flights: python -m task2drone.race --help."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .adapters.mujoco import BACKEND, FIDELITY, MujocoTaskEvaluator, RaceSettings, race_mission
from .catalog import SyntheticCatalog, flight_catalog
from .bench import bench_catalog
from .tracks import PROFILES
from .evaluation import EvaluationCache, EvaluationService
from .models import CandidateDesign
from .inner import InnerSettings
from .adapters.tuned import TunedTaskEvaluator, BACKEND as TUNED_BACKEND
from .optimize import write_json
from .replay import save_winner
from .search import OptimizationRun, SearchConfig, optimize, pareto_front


def run_race(
    output: Path, config: SearchConfig, *, max_evaluations: int = 8,
    cost_budget_usd: float = 500, settings: RaceSettings | InnerSettings = RaceSettings(),
    evaluation_seeds: tuple[int, ...] = (0,), cache_path: Path | None = None,
    catalog: SyntheticCatalog | None = None, environment_id: str = "alan_figure8_v1",
    payload_mass_kg: float = 0., baseline_candidate: CandidateDesign | None = None,
) -> OptimizationRun:
    output = Path(output)
    if output.exists():
        raise ValueError(f"output directory already exists: {output}")
    catalog = catalog if catalog is not None else flight_catalog()
    mission = race_mission(max_cost_usd=cost_budget_usd, environment_id=environment_id,
                           payload_mass_kg=payload_mass_kg)
    if isinstance(settings,InnerSettings):
        evaluator_factory,backend=TunedTaskEvaluator,TUNED_BACKEND
    elif isinstance(settings,RaceSettings):
        evaluator_factory,backend=MujocoTaskEvaluator,BACKEND
    else:
        raise ValueError("settings must be RaceSettings or InnerSettings")
    if baseline_candidate is None:
        baseline_candidate = (CandidateDesign("pair_5in", "battery_light", "frame_compact")
                              if catalog.catalog_id == "synthetic-mujoco-racing-v1"
                              else CandidateDesign("emax_2207_1700_hq5543", "tattu_1050_6s", "estimated_5in"))
    service = EvaluationService(
        catalog, mission, evaluator_factory(), max_evaluations=max_evaluations,
        evaluation_seeds=evaluation_seeds, backend=backend, fidelity=FIDELITY,
        inner_loop_settings=settings.to_dict(), cache=EvaluationCache(cache_path),
        log_path=output / "trials.jsonl",
    )
    run = optimize(service, config)
    write_json(output / "run.json", run.to_dict())
    baseline_service = EvaluationService(
        catalog, mission, evaluator_factory(), max_evaluations=len(evaluation_seeds),
        evaluation_seeds=evaluation_seeds, backend=backend, fidelity=FIDELITY,
        inner_loop_settings=settings.to_dict(),
    )
    baseline = baseline_service.evaluate(baseline_candidate)
    write_json(output / "baseline.json", baseline.to_dict())
    fixed_settings = RaceSettings(min_lap_time_s=9, max_lap_time_s=9,
                                  max_wall_time_s=settings.max_wall_time_s)
    fixed_service = EvaluationService(
        catalog, mission, MujocoTaskEvaluator(), max_evaluations=len(evaluation_seeds),
        evaluation_seeds=evaluation_seeds, backend=BACKEND, fidelity=FIDELITY,
        inner_loop_settings=fixed_settings.to_dict(),
    )
    fixed = fixed_service.evaluate(baseline_candidate)
    write_json(output / "fixed_reference_baseline.json", fixed.to_dict())
    write_json(output / "problem.json", {
        "catalog": catalog.to_dict(), "mission": mission.to_dict(), "backend": backend, "fidelity": FIDELITY,
        "inner_loop_settings": settings.to_dict(), "evaluation_seeds": list(evaluation_seeds),
        "max_evaluations": max_evaluations, "energy_model": catalog.vehicle_model_version,
    })
    write_json(output / "pareto.json", {"objectives": ["time_s", "energy_wh", "cost_usd"],
                                        "designs": [t.to_dict() for t in pareto_front(run.trials, ("time_s", "energy_wh", "cost_usd"))]})
    summary = run.summary()
    best = run.best
    baseline_value = baseline.objective_value(config.objective)
    best_value = best.objective_value(config.objective) if best else None
    summary.update({
        "baseline_objective": baseline_value, "baseline_backend_evaluations": baseline.backend_evaluations,
        "fixed_reference_baseline_time_s": fixed.objective_value("time_s"),
        "fixed_reference_baseline_backend_evaluations": fixed.backend_evaluations,
        "improvement_over_fixed_fraction": (baseline_value - best_value) / baseline_value
        if baseline_value is not None and best_value is not None and baseline_value > 0 else None,
        "replay_validation_rollouts": 1 if best else 0,
        "best_flight": str(save_winner(best, output)) if best else None,
        "physics_rollouts": service.evaluator.physics_rollouts,
        "baseline_physics_rollouts": baseline_service.evaluator.physics_rollouts,
        "fixed_reference_baseline_physics_rollouts": fixed_service.evaluator.physics_rollouts,
        "total_physics_rollouts": service.evaluator.physics_rollouts
        + baseline_service.evaluator.physics_rollouts + fixed_service.evaluator.physics_rollouts
        + (1 if best else 0),
    })
    write_json(output / "summary.json", summary)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("exhaustive", "random", "evolutionary"), default="evolutionary")
    parser.add_argument("--catalog", choices=("flight", "bench"), default="flight")
    parser.add_argument("--track", choices=tuple(PROFILES), default="alan_figure8_v1")
    parser.add_argument("--payload-mass-kg", type=float, default=0.)
    parser.add_argument("--max-evaluations", type=int, default=8)
    parser.add_argument("--optimizer-seed", type=int, default=0)
    parser.add_argument("--evaluation-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--population-size", type=int, default=4)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--cost-budget-usd", type=float, default=500)
    parser.add_argument("--inner-mode",choices=("fixed","joint"),default="fixed")
    parser.add_argument("--inner-rollouts",type=int,default=32)
    parser.add_argument("--inner-optimizer-seed",type=int,default=0)
    parser.add_argument("--min-lap-time-s", type=float)
    parser.add_argument("--max-lap-time-s", type=float)
    parser.add_argument("--lap-time-step-s", type=float, default=0.5)
    parser.add_argument("--max-wall-time-s", type=float, default=90)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/mujoco_race"))
    args = parser.parse_args()
    try:
        config = SearchConfig(method=args.method, optimizer_seed=args.optimizer_seed,
                              population_size=args.population_size, max_generations=args.generations)
        minimum=args.min_lap_time_s if args.min_lap_time_s is not None else (3 if args.inner_mode=="joint" else 4)
        maximum=args.max_lap_time_s if args.max_lap_time_s is not None else (16 if args.inner_mode=="joint" else 8)
        settings=(InnerSettings(args.inner_rollouts,minimum,maximum,args.max_wall_time_s,args.inner_optimizer_seed)
                  if args.inner_mode=="joint" else RaceSettings(minimum,maximum,args.lap_time_step_s,args.max_wall_time_s))
        protocol=(f"{settings.rollout_budget} joint gain/path proposals" if isinstance(settings,InnerSettings)
                  else f"reference paces {settings.paces}")
        print(f"Running {args.method} on MuJoCo, up to {args.max_evaluations} hardware evaluations; {protocol}", flush=True)
        run = run_race(args.output, config, max_evaluations=args.max_evaluations,
                       cost_budget_usd=args.cost_budget_usd, settings=settings,
                       evaluation_seeds=tuple(args.evaluation_seeds), cache_path=args.cache,
                       catalog=bench_catalog() if args.catalog == "bench" else flight_catalog(),
                       environment_id=args.track, payload_mass_kg=args.payload_mass_kg)
        summary = json.loads((args.output / "summary.json").read_text())
        print(json.dumps({key: summary[key] for key in (
            "best_candidate", "best_metrics_mean", "backend_evaluations", "physics_rollouts",
            "baseline_objective", "improvement_over_fixed_fraction", "optimality_proven", "best_flight",
        )}, indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
