"""One evaluation path shared by every optimizer and the fixed-hardware baseline."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Literal

from .catalog import BuildError, SyntheticCatalog, build_vehicle
from .evaluator import TaskEvaluator
from .feasibility import screen, violation_scales
from .models import (
    CandidateDesign, EvaluationRequest, EvaluationResult, JsonModel, MissionSpec,
    ResolvedVehicle,
)
from .provenance import identifier, provenance

Objective = Literal["time_s", "energy_wh", "cost_usd"]


def validate_response(request: EvaluationRequest, result: EvaluationResult) -> None:
    if not isinstance(result, EvaluationResult):
        raise ValueError("evaluator must return an EvaluationResult")
    result.__post_init__()
    if result.provenance != provenance(request):
        raise ValueError("evaluator returned provenance for a different request")
    if not math.isclose(result.metrics.mass_kg, request.vehicle.total_mass_kg, rel_tol=1e-9):
        raise ValueError("evaluator returned a different vehicle mass")
    if not math.isclose(result.metrics.cost_usd, request.vehicle.cost_usd, rel_tol=1e-9):
        raise ValueError("evaluator returned a different vehicle cost")
    if result.metrics.success:
        if result.metrics.time_s > request.mission.max_time_s:
            raise ValueError("successful result exceeds the mission time limit")
        usable_energy = request.vehicle.battery_energy_wh * (1 - request.mission.energy_reserve_fraction)
        if result.metrics.energy_wh > usable_energy:
            raise ValueError("successful result exceeds the usable battery energy")


class EvaluationCache:
    """Full-request cache, optionally persisted as auditable request/result JSONL.

    Single-process append only. Backend tags MUST change when backend behavior
    changes. Failed/timeout results are retained for this seed/version as well;
    use a fresh cache to retry transient failures. No implicit optimizer resume.
    """

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path is not None else None
        self._results: dict[str, str] = {}
        if self.path is not None and self.path.exists():
            for number, line in enumerate(self.path.read_text().splitlines(), 1):
                try:
                    row = json.loads(line)
                    request = EvaluationRequest.from_dict(row["request"])
                    result = EvaluationResult.from_dict(row["result"])
                    validate_response(request, result)
                    key = identifier(request)
                    if key in self._results and self._results[key] != result.to_json():
                        raise ValueError("conflicting cache entries for the same request")
                    self._results[key] = result.to_json()
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"invalid cache line {number}: {exc}") from exc

    def contains(self, request: EvaluationRequest) -> bool:
        return identifier(request) in self._results

    def get(self, request: EvaluationRequest) -> EvaluationResult | None:
        saved = self._results.get(identifier(request))
        return None if saved is None else EvaluationResult.from_json(saved)

    def put(self, request: EvaluationRequest, result: EvaluationResult) -> None:
        validate_response(request, result)
        key = identifier(request)
        saved = result.to_json()
        if key in self._results:
            if saved != self._results[key]:
                raise ValueError("conflicting results for the same request")
            return
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as handle:
                handle.write(json.dumps({"request": request.to_dict(), "result": result.to_dict()},
                                        sort_keys=True, allow_nan=False) + "\n")
        self._results[key] = saved


@dataclass(frozen=True)
class Trial(JsonModel):
    candidate: CandidateDesign
    vehicle: ResolvedVehicle | None
    requests: list[EvaluationRequest]
    results: list[EvaluationResult]
    stage: Literal["build", "screen", "evaluate"]
    backend_evaluations: int
    cache_hits: int
    elapsed_s: float
    build_failure_code: str | None = None
    build_failure_message: str | None = None

    @property
    def feasible(self) -> bool:
        return bool(self.results) and all(
            r.status == "ok" and r.metrics.success
            and all(g <= 0 for g in r.constraint_violations.values())
            for r in self.results
        )

    def objective_value(self, objective: Objective) -> float | None:
        if not self.feasible:
            return None
        return mean(getattr(r.metrics, objective) for r in self.results)

    def ranking(self, objective: Objective) -> tuple:
        """Feasible first, then dimensionless violation, then backend/build errors.

        All evaluation seeds must succeed. Feasible objectives are seed means.
        Ties use catalog IDs, never incidental evaluation order.
        """
        tie = (self.candidate.propulsion_pair_id, self.candidate.battery_id, self.candidate.frame_id)
        if self.feasible:
            return (0, self.objective_value(objective), tie)
        if self.stage == "build":
            return (3, 0.0, tie)
        if any(r.status in ("failed", "timeout") for r in self.results):
            return (2, 0.0, tie)
        scales = violation_scales(self.vehicle, self.requests[0].mission)
        # Unknown adapter constraints are counted by number, rather than adding
        # incompatible physical units. An adapter may extend the documented scales.
        scores = [sum(max(0.0, g) / scales[key] if key in scales else float(g > 0)
                      for key, g in r.constraint_violations.items())
                  + float(not r.metrics.success and not any(g > 0 for g in r.constraint_violations.values()))
                  for r in self.results]
        return (1, mean(scores), tie)


class BudgetExhausted(RuntimeError):
    pass


class EvaluationService:
    """Snapshots inputs, screens cheaply, and charges only uncached backend calls.

    Repetition batches are atomic with respect to budget: a candidate is not
    started unless all its uncached seeds fit. Evaluation/optimizer seeds differ.
    """

    def __init__(
        self, catalog: SyntheticCatalog, mission: MissionSpec, evaluator: TaskEvaluator,
        *, max_evaluations: int, evaluation_seeds: tuple[int, ...] = (0,),
        backend: str = "mock-v1", fidelity: str = "synthetic",
        inner_loop_settings: dict[str, float | str | bool] | None = None,
        cache: EvaluationCache | None = None, log_path: Path | None = None,
    ):
        if type(max_evaluations) is not int or max_evaluations < 0:
            raise ValueError("max_evaluations must be a nonnegative integer")
        if not evaluation_seeds or len(set(evaluation_seeds)) != len(evaluation_seeds):
            raise ValueError("evaluation_seeds must be nonempty and unique")
        if any(type(seed) is not int or seed < 0 for seed in evaluation_seeds):
            raise ValueError("evaluation seeds must be nonnegative integers")
        self.catalog = SyntheticCatalog.from_dict(catalog.to_dict())
        self.mission = MissionSpec.from_dict(mission.to_dict())
        self.evaluator = evaluator
        self.max_evaluations = max_evaluations
        self.evaluation_seeds = tuple(evaluation_seeds)
        self.backend, self.fidelity = backend, fidelity
        self.settings = dict(inner_loop_settings or {})
        self.cache = cache if cache is not None else EvaluationCache()
        self.log_path = Path(log_path) if log_path is not None else None
        self.backend_evaluations = 0
        self.cache_hits = 0

    def evaluate(self, candidate: CandidateDesign) -> Trial:
        started = perf_counter()
        try:
            vehicle = build_vehicle(candidate, self.mission, self.catalog)
        except BuildError as exc:
            return self._record(Trial(candidate, None, [], [], "build", 0, 0,
                                      perf_counter() - started, exc.code, str(exc)))
        requests = [EvaluationRequest(
            vehicle, self.mission, seed, self.backend, self.fidelity, dict(self.settings)
        ) for seed in self.evaluation_seeds]
        rejected = screen(requests[0])
        if rejected is not None:
            results = [screen(request) for request in requests]
            return self._record(Trial(candidate, vehicle, requests, results, "screen", 0, 0,
                                      perf_counter() - started))
        needed = sum(not self.cache.contains(request) for request in requests)
        if self.backend_evaluations + needed > self.max_evaluations:
            raise BudgetExhausted("not enough backend evaluations for the full seed batch")
        results = []
        hits = 0
        for request in requests:
            result = self.cache.get(request)
            if result is None:
                self.backend_evaluations += 1
                # Programming errors propagate. A real adapter translates known
                # simulator failures into structured timeout/failed outcomes.
                result = self.evaluator.evaluate(request)
                validate_response(request, result)
                self.cache.put(request, result)
            else:
                self.cache_hits += 1
                hits += 1
            results.append(result)
        return self._record(Trial(candidate, vehicle, requests, results, "evaluate", needed, hits,
                                  perf_counter() - started))

    def _record(self, trial: Trial) -> Trial:
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as handle:
                handle.write(json.dumps(trial.to_dict(), sort_keys=True, allow_nan=False) + "\n")
        return trial
