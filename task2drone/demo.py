"""Run with python -m task2drone.demo. Every number is synthetic."""

import json
from dataclasses import replace

from .catalog import build_vehicle, synthetic_catalog
from .evaluator import TaskEvaluator
from .mock import MockTaskEvaluator
from .models import CandidateDesign, EvaluationRequest, EvaluationResult, MissionSpec


def evaluate_example(
    evaluator: TaskEvaluator, mission: MissionSpec
) -> tuple[EvaluationRequest, EvaluationResult]:
    candidate = CandidateDesign("pair_eco", "battery_4s", "frame_small")
    vehicle = build_vehicle(candidate, mission, synthetic_catalog())
    request = EvaluationRequest(vehicle, mission, seed=42)
    # Exercise exactly the transport seam a future external adapter can use.
    restored_request = EvaluationRequest.from_json(request.to_json())
    result = evaluator.evaluate(restored_request)
    restored_result = EvaluationResult.from_json(result.to_json())
    return restored_request, restored_result


def main() -> None:
    evaluator: TaskEvaluator = MockTaskEvaluator()
    mission = MissionSpec(task_id="racing", environment_id="synthetic_course_v1")
    examples = {}
    for name, spec in (("feasible", mission), ("infeasible", replace(mission, max_cost_usd=200.0))):
        request, result = evaluate_example(evaluator, spec)
        examples[name] = {"request": request.to_dict(), "result": result.to_dict()}
    print(json.dumps(examples, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
