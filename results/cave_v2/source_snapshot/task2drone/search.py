"""Discrete exhaustive, uniform random, and elitist categorical genetic search.

No optimizer knows the evaluator implementation. The only score is a named raw
metric after feasibility checks; failures remain available in the trial history.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from .catalog import SyntheticCatalog
from .evaluation import BudgetExhausted, EvaluationService, Objective, Trial
from .models import CandidateDesign, JsonModel


@dataclass(frozen=True)
class SearchConfig(JsonModel):
    method: Literal["exhaustive", "random", "evolutionary"] = "evolutionary"
    optimizer_seed: int = 0
    objective: Objective = "time_s"
    population_size: int = 12
    max_generations: int = 100
    mutation_rate: float = 0.25
    crossover_rate: float = 0.9
    immigrant_rate: float = 0.15
    tournament_size: int = 3

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.optimizer_seed < 0:
            raise ValueError("optimizer_seed must be nonnegative")
        if self.population_size < 2 or self.max_generations < 1 or self.tournament_size < 1:
            raise ValueError("population_size >= 2, max_generations >= 1, tournament_size >= 1 required")
        for name in ("mutation_rate", "crossover_rate", "immigrant_rate"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")


class DesignSpace:
    """Mixed-radix indexing uses sorted IDs; storage is O(sum of axis sizes)."""

    def __init__(self, catalog: SyntheticCatalog):
        catalog.__post_init__()
        self.axes = (tuple(sorted(catalog.propulsion_pairs)), tuple(sorted(catalog.batteries)),
                     tuple(sorted(catalog.frames)))
        self.size = math.prod(len(axis) for axis in self.axes)
        self._positions = [{value: i for i, value in enumerate(axis)} for axis in self.axes]

    def candidate(self, index: int) -> CandidateDesign:
        if type(index) is not int or not 0 <= index < self.size:
            raise ValueError("design index outside search space")
        values = []
        for axis in reversed(self.axes):
            index, position = divmod(index, len(axis))
            values.append(axis[position])
        return CandidateDesign(*reversed(values))

    def index(self, candidate: CandidateDesign) -> int:
        result = 0
        values = (candidate.propulsion_pair_id, candidate.battery_id, candidate.frame_id)
        for axis, positions, value in zip(self.axes, self._positions, values):
            if value not in positions:
                raise ValueError(f"candidate ID outside search space: {value}")
            result = result * len(axis) + positions[value]
        return result


class _UnseenPool:
    """Sparse Fisher-Yates pool: uniform draws/removals, no product-sized array."""

    def __init__(self, size: int):
        self.remaining = size
        self.seen: set[int] = set()
        self._values: dict[int, int] = {}
        self._positions: dict[int, int] = {}

    def remove(self, value: int) -> None:
        if value in self.seen:
            raise ValueError("design already visited")
        position = self._positions.get(value, value)
        last_position = self.remaining - 1
        last_value = self._values.get(last_position, last_position)
        if position != last_position:
            self._values[position] = last_value
            self._positions[last_value] = position
        self._values.pop(last_position, None)
        self._positions.pop(value, None)
        self.seen.add(value)
        self.remaining -= 1

    def draw(self, rng: random.Random) -> int:
        if not self.remaining:
            raise ValueError("search space exhausted")
        position = rng.randrange(self.remaining)
        value = self._values.get(position, position)
        self.remove(value)
        return value


@dataclass(frozen=True)
class ProgressPoint(JsonModel):
    candidate_trials: int
    backend_evaluations: int
    best_objective: float | None
    elapsed_s: float


@dataclass(frozen=True)
class OptimizationRun(JsonModel):
    config: SearchConfig
    search_space_size: int
    stop_reason: Literal["space_exhausted", "evaluation_budget", "generation_limit"]
    trials: list[Trial]
    progress: list[ProgressPoint]
    backend_evaluations: int
    cache_hits: int
    duplicate_proposals: int
    generations: int
    wall_time_s: float

    @property
    def best(self) -> Trial | None:
        feasible = [trial for trial in self.trials if trial.feasible]
        return min(feasible, key=lambda t: t.ranking(self.config.objective), default=None)

    @property
    def enumeration_complete(self) -> bool:
        return self.stop_reason == "space_exhausted" and len(self.trials) == self.search_space_size

    @property
    def outcomes_known(self) -> bool:
        return all(r.status not in ("failed", "timeout") for t in self.trials for r in t.results)

    @property
    def optimality_proven(self) -> bool:
        # A proof is limited to this finite catalog, model, and evaluation seeds.
        return self.best is not None and self.enumeration_complete and self.outcomes_known

    @property
    def infeasibility_proven(self) -> bool:
        return self.best is None and self.enumeration_complete and self.outcomes_known

    def summary(self) -> dict:
        best = self.best
        feasible = sum(t.feasible for t in self.trials)
        first = next((p for p in self.progress if p.best_objective is not None), None)
        return {
            "method": self.config.method, "optimizer_seed": self.config.optimizer_seed,
            "objective": self.config.objective, "stop_reason": self.stop_reason,
            "optimality_proven": self.optimality_proven, "infeasibility_proven": self.infeasibility_proven,
            "enumeration_complete": self.enumeration_complete, "search_space_size": self.search_space_size,
            "candidate_trials": len(self.trials), "backend_evaluations": self.backend_evaluations,
            "cache_hits": self.cache_hits, "duplicate_proposals": self.duplicate_proposals,
            "generations": self.generations, "feasible_trials": feasible,
            "feasibility_rate": feasible / len(self.trials) if self.trials else 0.0,
            "build_rejections": sum(t.stage == "build" for t in self.trials),
            "static_rejections": sum(t.stage == "screen" for t in self.trials),
            "evaluations_to_first_feasible": first.backend_evaluations if first else None,
            "time_to_first_feasible_s": first.elapsed_s if first else None,
            "wall_time_s": self.wall_time_s,
            "best_objective": best.objective_value(self.config.objective) if best else None,
            "best_candidate": best.candidate.to_dict() if best else None,
            "best_metrics_mean": {
                key: best.objective_value(key) for key in ("time_s", "energy_wh", "cost_usd")
            } | {"mass_kg": best.vehicle.total_mass_kg} if best else None,
            "best_bom": best.vehicle.to_dict() if best else None,
        }


def breed(
    first: CandidateDesign, second: CandidateDesign, space: DesignSpace,
    config: SearchConfig, rng: random.Random,
) -> CandidateDesign:
    """Uniform categorical crossover; mutation picks a different legal ID."""
    parents = ((first.propulsion_pair_id, first.battery_id, first.frame_id),
               (second.propulsion_pair_id, second.battery_id, second.frame_id))
    crossing = rng.random() < config.crossover_rate
    child = []
    for i, axis in enumerate(space.axes):
        gene = parents[rng.randrange(2) if crossing else 0][i]
        if len(axis) > 1 and rng.random() < config.mutation_rate:
            gene = rng.choice([value for value in axis if value != gene])
        child.append(gene)
    return CandidateDesign(*child)


def optimize(service: EvaluationService, config: SearchConfig = SearchConfig()) -> OptimizationRun:
    """Run one isolated search. Use a fresh service for a fair algorithm trial."""
    if service.backend_evaluations or service.cache_hits:
        raise ValueError("use a fresh EvaluationService for each optimization run")
    config.__post_init__()
    space, rng = DesignSpace(service.catalog), random.Random(config.optimizer_seed)
    pool = _UnseenPool(space.size)
    trials: list[Trial] = []
    progress: list[ProgressPoint] = []
    started = perf_counter()
    best_value = None
    duplicate_proposals = generations = 0
    stop = "space_exhausted"

    def visit(index: int) -> Trial:
        nonlocal best_value
        trial = service.evaluate(space.candidate(index))
        trials.append(trial)
        value = trial.objective_value(config.objective)
        if value is not None:
            best_value = value if best_value is None else min(best_value, value)
        progress.append(ProgressPoint(len(trials), service.backend_evaluations, best_value,
                                      perf_counter() - started))
        return trial

    try:
        if config.method == "exhaustive":
            for index in range(space.size):
                pool.remove(index)
                visit(index)
        elif config.method == "random":
            while pool.remaining:
                visit(pool.draw(rng))
        else:
            population = [visit(pool.draw(rng)) for _ in range(min(config.population_size, space.size))]

            def tournament() -> CandidateDesign:
                choices = rng.choices(population, k=config.tournament_size)
                return min(choices, key=lambda t: t.ranking(config.objective)).candidate

            while pool.remaining and generations < config.max_generations:
                generations += 1
                offspring = []
                for _ in range(min(config.population_size, pool.remaining)):
                    index = None
                    if rng.random() >= config.immigrant_rate:
                        for _attempt in range(24):
                            child = breed(tournament(), tournament(), space, config, rng)
                            proposal = space.index(child)
                            if proposal not in pool.seen:
                                index = proposal
                                pool.remove(index)
                                break
                            duplicate_proposals += 1
                    # Bounded retries and random immigrants prevent a collapsed
                    # population from hanging on already evaluated candidates.
                    if index is None:
                        index = pool.draw(rng)
                    offspring.append(visit(index))
                population = sorted(population + offspring,
                                    key=lambda t: t.ranking(config.objective))[:config.population_size]
            if pool.remaining:
                stop = "generation_limit"
    except BudgetExhausted:
        stop = "evaluation_budget"
    return OptimizationRun(config, space.size, stop, trials, progress,
                           service.backend_evaluations, service.cache_hits, duplicate_proposals,
                           generations, perf_counter() - started)


def pareto_front(trials: list[Trial], objectives: tuple[Objective, ...] = ("time_s", "energy_wh")) -> list[Trial]:
    """Nondominated feasible seed means; all named objectives are minimized.

    This is analysis of visited designs, not an NSGA-II search. Equal-metric
    different hardware choices are retained; repeated candidates are deduplicated.
    """
    if len(objectives) < 2 or any(key not in ("time_s", "energy_wh", "cost_usd") for key in objectives):
        raise ValueError("Pareto analysis needs at least two supported objectives")
    feasible = {trial.candidate: trial for trial in trials if trial.feasible}
    points = [(trial, tuple(trial.objective_value(key) for key in objectives)) for trial in feasible.values()]
    front = [trial for trial, values in points if not any(
        all(a <= b for a, b in zip(other_values, values))
        and any(a < b for a, b in zip(other_values, values))
        for _, other_values in points
    )]
    return sorted(front, key=lambda t: (t.objective_value(objectives[0]), t.candidate.to_json()))
