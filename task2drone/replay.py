"""Replay a saved successful MuJoCo winner: mjpython -m task2drone.replay PATH."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .adapters.mujoco import (
    FlightOutcome, RaceSettings, create_sim, run_flight, validate_request,
)
from .evaluation import Trial, validate_response
from .models import EvaluationRequest, EvaluationResult, JsonModel


@dataclass(frozen=True)
class FlightArtifact(JsonModel):
    request: EvaluationRequest
    result: EvaluationResult
    outcome: FlightOutcome
    schema_version: str = "1.0"


def load_flight(path: Path) -> FlightArtifact:
    artifact = FlightArtifact.from_json(Path(path).read_text())
    validate_artifact(artifact)
    return artifact


def validate_artifact(artifact: FlightArtifact) -> None:
    plan = _selected_plan(artifact.request, artifact.result)
    settings = validate_request(artifact.request) if plan is None else None
    validate_response(artifact.request, artifact.result)
    selected = json.loads(artifact.result.diagnostics["selected_flight"])
    if not artifact.result.metrics.success or not artifact.outcome.success:
        raise ValueError("a replay artifact must contain a successful flight")
    pace = artifact.outcome.reference_lap_time_s
    valid_pace = (any(math.isclose(pace, p) for p in settings.paces) if plan is None
                  else math.isclose(pace, plan.reference_lap_time_s))
    if not valid_pace or not math.isclose(pace, selected["reference_lap_time_s"]):
        raise ValueError("replay pace differs from the evaluated winner")
    if not math.isclose(artifact.outcome.lap_time_s, artifact.result.metrics.time_s, abs_tol=1e-8):
        raise ValueError("replay lap time differs from the evaluated winner")
    expected = FlightOutcome.from_dict(selected).to_dict()
    recorded = artifact.outcome.to_dict()
    if any(recorded[key] != expected[key] for key in expected if key != "trajectory"):
        raise ValueError("recorded flight outcome contradicts the evaluated winner")
    if (artifact.outcome.failure_code is not None or artifact.outcome.failure_message is not None
            or [index for _, index in artifact.outcome.gates_passed] != [0, 1, 2, 3, 4, 5, 0]):
        raise ValueError("recorded flight does not contain a successful ordered lap")
    if not math.isclose(artifact.outcome.lap_energy_wh, artifact.result.metrics.energy_wh, abs_tol=1e-10):
        raise ValueError("recorded lap energy contradicts the evaluated result")


def _selected_plan(request, result):
    from .adapters.tuned import BACKEND as TUNED_BACKEND, selected_plan
    return selected_plan(request, result) if request.backend == TUNED_BACKEND else None


def create_replay_sim(artifact: FlightArtifact):
    return create_sim(artifact.request, artifact.outcome.reference_lap_time_s,
                      plan=_selected_plan(artifact.request, artifact.result))


def save_winner(trial: Trial, output: Path) -> Path:
    if not trial.feasible:
        raise ValueError("cannot replay an unsuccessful candidate")
    request, result = trial.requests[0], trial.results[0]
    selected = json.loads(result.diagnostics["selected_flight"])
    outcome = run_flight(request, selected["reference_lap_time_s"], record=True,
                         plan=_selected_plan(request, result))
    if not outcome.success or not math.isclose(outcome.lap_time_s, result.metrics.time_s, abs_tol=1e-8):
        raise ValueError("winning flight did not reproduce; refusing to save a misleading replay")
    path = Path(output) / "best_flight.json"
    artifact = FlightArtifact(request, result, outcome)
    validate_artifact(artifact)
    path.write_text(artifact.to_json() + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flight", type=Path)
    parser.add_argument("--check", action="store_true", help="validate artifact and reconstruct physics without opening a window")
    parser.add_argument("--video", type=Path, help="render an MP4 instead of opening the interactive viewer")
    parser.add_argument("--seconds", type=float, help="replay duration; defaults to recorded flight plus 2 seconds")
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    try:
        if args.video and sys.platform.startswith("linux"):
            os.environ.setdefault("MUJOCO_GL", "egl")
        artifact = load_flight(args.flight)
        duration = args.seconds if args.seconds is not None else artifact.outcome.sim_time_s + 2
        if not math.isfinite(duration) or duration <= 0 or args.fps <= 0:
            raise ValueError("duration and fps must be positive")
        sim = create_replay_sim(artifact)
        print(json.dumps({"candidate": artifact.request.vehicle.components.to_dict(),
                          "lap_time_s": artifact.outcome.lap_time_s,
                          "estimated_lap_energy_wh": artifact.outcome.lap_energy_wh,
                          "reference_lap_time_s": artifact.outcome.reference_lap_time_s}, indent=2), flush=True)
        if args.check:
            return
        from sim.render_demo import run_headless, run_viewer
        if args.video:
            video, snapshot = run_headless(sim, duration, str(args.video), args.fps)
            print(f"Video: {video}\nSnapshot: {snapshot}")
        else:
            run_viewer(sim, duration)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
