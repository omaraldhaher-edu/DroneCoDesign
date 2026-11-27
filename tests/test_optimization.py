import json
import random
import subprocess
import sys
from dataclasses import replace

import pytest

from task2drone.benchmark import benchmark
from task2drone.catalog import study_catalog, synthetic_catalog
from task2drone.evaluation import BudgetExhausted, EvaluationCache, EvaluationService, Trial
from task2drone.mock import MockTaskEvaluator
from task2drone.models import CandidateDesign, MissionSpec
from task2drone.optimize import load_evaluator
from task2drone.search import DesignSpace, OptimizationRun, SearchConfig, _UnseenPool, breed, optimize, pareto_front


class CountingEvaluator:
    def __init__(self):
        self.calls = []

    def evaluate(self, request):
        self.calls.append(request)
        return MockTaskEvaluator().evaluate(request)


@pytest.fixture
def mission():
    return MissionSpec("racing", "synthetic_course_v1")


@pytest.fixture
def candidate():
    return CandidateDesign("pair_eco", "battery_4s", "frame_small")


def service(mission, evaluator=None, **kwargs):
    return EvaluationService(kwargs.pop("catalog", study_catalog()), mission,
                             evaluator if evaluator is not None else MockTaskEvaluator(),
                             max_evaluations=kwargs.pop("max_evaluations", 100), **kwargs)


def test_catalog_round_trip_and_space_does_not_depend_on_insertion_order():
    catalog = study_catalog()
    assert type(catalog).from_json(catalog.to_json()) == catalog
    reversed_catalog = replace(catalog, propulsion_pairs=dict(reversed(list(catalog.propulsion_pairs.items()))))
    first, second = DesignSpace(catalog), DesignSpace(reversed_catalog)
    assert first.size == 64
    assert len({first.candidate(i) for i in range(first.size)}) == 64
    for i in range(first.size):
        assert first.candidate(i) == second.candidate(i)
        assert first.index(first.candidate(i)) == i


@pytest.mark.parametrize("seed", range(8))
def test_sparse_pool_removal_and_uniform_draws_form_a_permutation(seed):
    rng = random.Random(seed)
    pool = _UnseenPool(100)
    removed = [90, 0, 99, 45]
    for value in removed:
        pool.remove(value)
    drawn = [pool.draw(rng) for _ in range(pool.remaining)]
    assert set(drawn) == set(range(100)) - set(removed)
    assert len(drawn) == len(set(drawn))
    assert pool.remaining == 0


def test_build_and_static_rejections_never_invoke_backend(mission, candidate):
    evaluator = CountingEvaluator()
    current = service(replace(mission, max_cost_usd=1), evaluator, max_evaluations=0)
    rejected = current.evaluate(candidate)
    assert rejected.stage == "screen" and rejected.results[0].failure_code == "STATIC_CONSTRAINT_VIOLATION"
    assert rejected.results[0].constraint_violations["static.cost_usd"] == 294
    invalid = current.evaluate(replace(candidate, battery_id="battery_6s"))
    assert invalid.stage == "build" and invalid.build_failure_code == "INCOMPATIBLE_VOLTAGE"
    unknown = current.evaluate(replace(candidate, frame_id="unknown"))
    assert unknown.build_failure_code == "UNKNOWN_COMPONENT"
    assert not evaluator.calls and current.backend_evaluations == 0


def test_seed_batch_budget_is_atomic_and_cached_repeats_are_free(mission, candidate):
    evaluator = CountingEvaluator()
    current = service(mission, evaluator, max_evaluations=3, evaluation_seeds=(7, 8))
    first = current.evaluate(candidate)
    assert first.feasible and first.backend_evaluations == 2
    cached = current.evaluate(candidate)
    assert cached.results == first.results and cached.cache_hits == 2 and cached.backend_evaluations == 0
    with pytest.raises(BudgetExhausted):
        current.evaluate(replace(candidate, frame_id="frame_large"))
    assert len(evaluator.calls) == 2  # No partially evaluated second candidate.
    assert current.backend_evaluations == 2


def test_service_snapshots_mission_catalog_and_settings(mission, candidate):
    catalog = study_catalog()
    settings = {"speed_scale": 1.0}
    current = service(mission, catalog=catalog, inner_loop_settings=settings)
    catalog.frames.clear()
    settings["speed_scale"] = 0.5
    assert current.evaluate(candidate).feasible
    assert current.settings["speed_scale"] == 1


def test_cache_persistence_round_trip_and_replay_without_backend(mission, candidate, tmp_path):
    cache_file, log_file = tmp_path / "cache.jsonl", tmp_path / "trials.jsonl"
    original = service(mission, cache=EvaluationCache(cache_file), log_path=log_file).evaluate(candidate)
    evaluator = CountingEvaluator()
    replay = service(mission, evaluator, max_evaluations=0, cache=EvaluationCache(cache_file)).evaluate(candidate)
    assert replay.results == original.results and replay.cache_hits == 1
    assert not evaluator.calls
    saved = Trial.from_dict(json.loads(log_file.read_text()))
    assert saved == original
    # Returned dictionary fields cannot corrupt the serialized cache snapshot.
    replay.results[0].diagnostics["modified"] = "yes"
    again = service(mission, cache=EvaluationCache(cache_file)).evaluate(candidate)
    assert "modified" not in again.results[0].diagnostics


def test_cache_keys_include_every_reproducible_input(mission, candidate):
    cache = EvaluationCache()
    original = service(mission, cache=cache).evaluate(candidate).requests[0]
    changed = [
        replace(original, seed=1), replace(original, backend="mock-v2"),
        replace(original, fidelity="other"),
        replace(original, mission=replace(mission, max_cost_usd=450)),
        replace(original, mission=replace(mission, environment_id="other")),
        replace(original, inner_loop_settings={"speed_scale": 0.9}),
        replace(original, vehicle=replace(original.vehicle, model_version="synthetic-v2")),
        replace(original, vehicle=replace(original.vehicle, battery_energy_wh=41)),
    ]
    assert cache.contains(original)
    assert all(not cache.contains(request) for request in changed)


def test_corrupt_cache_and_bad_backend_response_rejected(mission, candidate, tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"request": {}}\n')
    with pytest.raises(ValueError, match="invalid cache line 1"):
        EvaluationCache(path)

    class WrongRequest:
        def evaluate(self, request):
            return MockTaskEvaluator().evaluate(replace(request, seed=request.seed + 1))

    with pytest.raises(ValueError, match="different request"):
        service(mission, WrongRequest()).evaluate(candidate)

    class Broken:
        def evaluate(self, request):
            raise RuntimeError("programming bug")

    with pytest.raises(RuntimeError, match="programming bug"):
        service(mission, Broken()).evaluate(candidate)


@pytest.mark.parametrize("changes, message", [
    ({"time_s": 10000.0}, "time limit"),
    ({"energy_wh": 10000.0}, "battery energy"),
])
def test_backend_cannot_claim_success_while_exceeding_raw_metric_limits(mission, candidate, changes, message):
    class ContradictoryBackend:
        def evaluate(self, request):
            result = MockTaskEvaluator().evaluate(request)
            return replace(result, metrics=replace(result.metrics, **changes))

    with pytest.raises(ValueError, match=message):
        service(mission, ContradictoryBackend()).evaluate(candidate)


def test_exhaustive_oracle_accounts_for_every_design(mission):
    evaluator = CountingEvaluator()
    run = optimize(service(mission, evaluator), SearchConfig(method="exhaustive"))
    assert len(run.trials) == run.search_space_size == 64
    assert run.backend_evaluations == len(evaluator.calls) == 25
    assert run.optimality_proven and run.stop_reason == "space_exhausted"
    assert run.best.candidate == CandidateDesign("pair_sport", "battery_4s", "frame_small")
    assert run.best.objective_value("time_s") == pytest.approx(111.62872385051406)
    assert run.summary()["build_rejections"] + run.summary()["static_rejections"] + run.backend_evaluations == 64
    assert OptimizationRun.from_json(run.to_json()) == run


@pytest.mark.parametrize("method", ["exhaustive", "random", "evolutionary"])
def test_full_budget_algorithms_match_oracle_and_never_repeat(mission, method):
    run = optimize(service(mission), SearchConfig(method=method, optimizer_seed=11, population_size=4))
    assert run.optimality_proven
    assert run.best.candidate == CandidateDesign("pair_sport", "battery_4s", "frame_small")
    assert len({trial.candidate for trial in run.trials}) == len(run.trials) == 64
    assert run.cache_hits == 0


@pytest.mark.parametrize("method", ["exhaustive", "random", "evolutionary"])
def test_tight_budgets_are_reproducible_and_never_exceeded(mission, method):
    config = SearchConfig(method=method, optimizer_seed=19, population_size=4)
    first = optimize(service(mission, max_evaluations=5, evaluation_seeds=(0, 1)), config)
    second = optimize(service(mission, max_evaluations=5, evaluation_seeds=(0, 1)), config)
    assert first.stop_reason == "evaluation_budget"
    assert first.backend_evaluations == second.backend_evaluations == 4
    assert [t.candidate for t in first.trials] == [t.candidate for t in second.trials]
    assert [t.results for t in first.trials] == [t.results for t in second.trials]
    observed = [p.best_objective for p in first.progress if p.best_objective is not None]
    assert observed == sorted(observed, reverse=True)
    assert not first.optimality_proven


def test_infeasible_space_terminates_without_claiming_a_best(mission):
    run = optimize(service(replace(mission, max_cost_usd=1), max_evaluations=0), SearchConfig())
    assert len(run.trials) == 64 and run.stop_reason == "space_exhausted"
    assert run.best is None and run.backend_evaluations == 0
    assert run.summary()["best_bom"] is None and not run.optimality_proven
    assert run.infeasibility_proven


def test_seed_means_and_all_seed_success_are_required(mission, candidate):
    class SeedAware:
        def evaluate(self, request):
            result = MockTaskEvaluator().evaluate(request)
            if request.seed == 1:
                result = replace(result, metrics=replace(result.metrics, time_s=result.metrics.time_s + 10))
                if request.vehicle.components.propulsion_pair_id == "pair_sport":
                    result = replace(result, metrics=replace(result.metrics, success=False),
                                     failure_code="TASK_FAILURE", failure_message="Failure on second seed")
            return result

    repeated = service(mission, SeedAware(), evaluation_seeds=(0, 1)).evaluate(candidate)
    assert repeated.objective_value("time_s") == pytest.approx(repeated.results[0].metrics.time_s + 5)
    run = optimize(service(mission, SeedAware(), evaluation_seeds=(0, 1)), SearchConfig(method="exhaustive"))
    assert run.best.candidate.propulsion_pair_id != "pair_sport"
    assert not any(t.feasible for t in run.trials if t.candidate.propulsion_pair_id == "pair_sport")


def test_named_objective_changes_selection(mission):
    time = optimize(service(mission), SearchConfig(method="exhaustive", objective="time_s"))
    energy = optimize(service(mission), SearchConfig(method="exhaustive", objective="energy_wh"))
    assert time.best.candidate != energy.best.candidate
    assert time.best.objective_value("time_s") < energy.best.objective_value("time_s")
    assert energy.best.objective_value("energy_wh") < time.best.objective_value("energy_wh")


def test_terminated_backend_is_not_mistaken_for_proven_optimum(mission):
    class TimeoutSport:
        def evaluate(self, request):
            result = MockTaskEvaluator().evaluate(request)
            if request.vehicle.components.propulsion_pair_id == "pair_sport":
                return replace(result, status="timeout", metrics=replace(result.metrics, success=False),
                               failure_code="SOLVER_TIMEOUT", failure_message="Known backend timeout")
            return result

    run = optimize(service(mission, TimeoutSport()), SearchConfig(method="exhaustive"))
    assert run.stop_reason == "space_exhausted" and run.best is not None
    assert not run.optimality_proven
    assert all(trial.candidate.propulsion_pair_id != "pair_sport" for trial in run.trials if trial.feasible)


def test_real_genetic_operators_use_crossover_and_categorical_mutation():
    space = DesignSpace(study_catalog())
    first, second = space.candidate(0), space.candidate(space.size - 1)
    rng = random.Random(0)
    crossed = {breed(first, second, space, SearchConfig(mutation_rate=0, crossover_rate=1), rng)
               for _ in range(40)}
    assert len(crossed) > 2 and first in crossed and second in crossed
    mutated = breed(first, first, space, SearchConfig(mutation_rate=1), rng)
    assert all(a != b for a, b in zip(first.to_dict().values(), mutated.to_dict().values()))
    assert 0 <= space.index(mutated) < space.size


def test_evolution_has_bounded_duplicates_and_generation_limit(mission):
    config = SearchConfig(population_size=2, max_generations=1, mutation_rate=0,
                          crossover_rate=0, immigrant_rate=0)
    run = optimize(service(mission), config)
    assert run.stop_reason == "generation_limit" and run.generations == 1
    assert len(run.trials) == 4 and run.duplicate_proposals > 0


def test_one_design_space_works_and_does_not_hang(mission, candidate):
    tiny = synthetic_catalog()
    catalog = replace(tiny, propulsion_pairs={"pair_eco": tiny.propulsion_pairs["pair_eco"]},
                      batteries={"battery_4s": tiny.batteries["battery_4s"]},
                      frames={"frame_small": tiny.frames["frame_small"]})
    run = optimize(service(mission, catalog=catalog), SearchConfig())
    assert run.best.candidate == candidate and len(run.trials) == 1 and run.optimality_proven


def test_ranking_uses_feasibility_and_normalized_constraints(mission, candidate):
    feasible = service(mission).evaluate(candidate)
    violated = service(replace(mission, max_cost_usd=200)).evaluate(candidate)
    unbuildable = service(mission).evaluate(replace(candidate, battery_id="battery_6s"))
    assert feasible.ranking("time_s") < violated.ranking("time_s") < unbuildable.ranking("time_s")
    assert violated.ranking("time_s")[1] == pytest.approx(95 / 200)


def test_pareto_front_has_no_dominated_or_infeasible_points(mission):
    run = optimize(service(mission), SearchConfig(method="exhaustive"))
    front = pareto_front(run.trials + run.trials, ("time_s", "energy_wh", "cost_usd"))
    assert front and len({t.candidate for t in front}) == len(front)
    for point in front:
        assert point.feasible
        assert not any(
            all(other.objective_value(k) <= point.objective_value(k) for k in ("time_s", "energy_wh", "cost_usd"))
            and any(other.objective_value(k) < point.objective_value(k) for k in ("time_s", "energy_wh", "cost_usd"))
            for other in run.trials if other.feasible
        )


def test_benchmark_is_fair_and_accounts_for_validation_and_oracle(mission, tmp_path):
    evaluator = CountingEvaluator()
    report, runs = benchmark(study_catalog(), mission, evaluator, optimizer_seeds=(0, 1),
                             budgets_usd=(300, 400), max_evaluations=4,
                             evaluation_seeds=(0, 1), validation_seeds=(99,),
                             oracle=True, output=tmp_path / "comparison")
    assert len(runs) == 12
    assert all(run.backend_evaluations <= 4 and run.cache_hits == 0 for _, run in runs)
    assert report["total_backend_evaluations"] == len(evaluator.calls)
    assert len(report["oracles"]) == 2 and all(row["optimality_proven"] for row in report["oracles"])
    assert all(row["absolute_gap_to_oracle"] is None or row["absolute_gap_to_oracle"] >= -1e-9
               for row in report["runs"])
    assert (tmp_path / "comparison" / "comparison.csv").exists()
    assert (tmp_path / "comparison" / "convergence.csv").exists()
    assert all(seed == 99 for seed in report["validation_seeds"])
    assert report["validation_backend_evaluations"] > 0
    with pytest.raises(ValueError, match="disjoint"):
        benchmark(study_catalog(), mission, evaluator, validation_seeds=(0,))


def test_held_out_failures_are_reported_without_selecting_a_new_winner(mission):
    class HeldOutFailure:
        def evaluate(self, request):
            result = MockTaskEvaluator().evaluate(request)
            if request.seed == 99 and request.vehicle.components.propulsion_pair_id == "pair_sport":
                return replace(result, metrics=replace(result.metrics, success=False),
                               failure_code="HELD_OUT_FAILURE", failure_message="Fails held-out condition")
            return result

    report, _ = benchmark(study_catalog(), mission, HeldOutFailure(), methods=("exhaustive",),
                          optimizer_seeds=(0,), budgets_usd=(500,), max_evaluations=100,
                          validation_seeds=(99,))
    winner = report["runs"][0]
    assert winner["best_candidate"]["propulsion_pair_id"] == "pair_sport"
    assert winner["held_out_validation"]["feasible"] is False
    assert winner["held_out_validation"]["objective"] is None


@pytest.mark.parametrize("changes", [
    {"population_size": 1}, {"max_generations": 0}, {"mutation_rate": 1.1},
    {"optimizer_seed": -1}, {"method": "fake"}, {"objective": "reward"},
])
def test_bad_optimizer_configuration_rejected(changes):
    with pytest.raises(ValueError):
        SearchConfig(**changes)


def test_cli_runs_from_normal_python_and_rejects_overwrite(tmp_path):
    output = tmp_path / "run"
    command = [sys.executable, "-m", "task2drone.optimize", "--method", "evolutionary",
               "--max-evaluations", "3", "--output", str(output)]
    completed = subprocess.run(command, text=True, capture_output=True)
    assert completed.returncode == 0, completed.stderr
    assert json.loads((output / "summary.json").read_text())["backend_evaluations"] == 3
    assert OptimizationRun.from_json((output / "run.json").read_text()).best is not None
    repeated = subprocess.run(command, text=True, capture_output=True)
    assert repeated.returncode != 0 and "already exists" in repeated.stderr
    assert isinstance(load_evaluator("task2drone.mock:MockTaskEvaluator"), MockTaskEvaluator)
