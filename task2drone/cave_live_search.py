"""Run a budgeted search with fresh native cave evaluations."""

import argparse
import json
from pathlib import Path

from .cave import cave_catalog, cave_mission
from .cave_live import BACKEND, FIDELITY
from .cave_live_study import CASES, LiveEvaluator, settings
from .evaluation import EvaluationService
from .runtime import runtime_provenance
from .search import SearchConfig, optimize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="shaft_dark")
    parser.add_argument("--budget", type=float, default=1250.)
    parser.add_argument("--evaluations", type=int, default=36)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--method", choices=("exhaustive","evolutionary","random"), default="evolutionary")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.budget <= 0 or args.evaluations < 1 or args.seed < 0:
        parser.error("budget and evaluation cap must be positive; seed must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    spec = CASES[args.case]
    service = EvaluationService(cave_catalog(), cave_mission(spec,budget_usd=args.budget),LiveEvaluator(),
        max_evaluations=args.evaluations, backend=BACKEND, fidelity=FIDELITY, inner_loop_settings=settings(spec),
        log_path=args.output/"trials.jsonl")
    start = runtime_provenance()
    run = optimize(service,SearchConfig(method=args.method,optimizer_seed=args.seed,population_size=8))
    flights = sum(int(res.diagnostics.get("native_runs",0)) for t in run.trials for res in t.results)
    result = {"format":"task2drone-native-live-search-v1","case":args.case,"budget_usd":args.budget,
              "config":run.config.to_dict(),"fidelity":FIDELITY,"runtime_start":start,
              "runtime_end":runtime_provenance(),"stopping_reason":run.stop_reason,
              "hardware_proposals":len(run.trials),"evaluator_calls":run.backend_evaluations,
              "native_flights":flights,"best":None if run.best is None else run.best.to_dict()}
    (args.output/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
