"""Compare equal-cap racing-plan transfer and pace adjustment on delivery missions."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import gzip
import hashlib
import json
from pathlib import Path

from .adapters.tuned import selected_plan
from .bench import bench_catalog, bench_manifest
from .catalog import BuildError, build_vehicle
from .delivery import (
    BACKEND, FIDELITY, HOME, PICKUP, DeliveryOutcome, DeliverySettings, DeliveryTaskEvaluator,
    build_delivery_request, delivery_mission, delivery_violations, load_delivery_artifact,
    parse_settings, replay_delivery,
)
from .evaluation import Trial, validate_response
from .evidence import _rollouts
from .inner import FlightPlan
from .models import CandidateDesign, EvaluationRequest, EvaluationResult
from .optimize import write_json
from .payload_gap import FIXED_HARDWARE
from .provenance import identifier
from .runtime import runtime_provenance
from .search import DesignSpace
from .tracks import gap_environment_id, track_profile

PACE_MULTIPLIERS = (1., 1.2, 1.4)
DEFAULT_SOURCE = Path("results/joint_tuning_v1/trials.jsonl.gz")


@dataclass(frozen=True)
class RacingSource:
    plan: FlightPlan | None
    request_id: str | None
    physics_rollouts: int
    failure_code: str | None


def load_racing_trials(source: Path, payload: float,
                       gaps: tuple[float, ...]) -> dict[float, dict[CandidateDesign, RacingSource]]:
    cells = {gap: {} for gap in gaps}
    catalog = bench_catalog()
    space = DesignSpace(catalog)
    catalog_designs = {space.candidate(i) for i in range(space.size)}
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            gap = row["gap_width_m"]
            if row["payload_mass_kg"] != payload or gap not in cells:
                continue
            trial = Trial.from_dict(row["trial"])
            if trial.candidate in cells[gap]:
                raise ValueError(f"duplicate source trial at gap {gap}: {trial.candidate}")
            if trial.stage == "build":
                data = RacingSource(None, None, 0, trial.build_failure_code)
            else:
                if len(trial.requests) != 1 or len(trial.results) != 1:
                    raise ValueError("the transfer protocol requires one source request per design")
                request, result = trial.requests[0], trial.results[0]
                validate_response(request, result)
                if (request.mission.environment_id != gap_environment_id(gap)
                        or request.mission.payload_mass_kg != payload or request.vehicle.components != trial.candidate
                        or request.vehicle != build_vehicle(trial.candidate, request.mission, catalog)):
                    raise ValueError("racing source provenance contradicts its cell or candidate")
                if result.status in ("failed", "timeout"):
                    raise ValueError("unknown racing outcome in transfer source")
                if "selected_plan" in result.diagnostics:
                    rollouts = _rollouts(result, request)
                    if (rollouts != 32 or request.inner_loop_settings.get("rollout_budget") != 32
                            or not json.loads(result.diagnostics["inner_search_completed"])):
                        raise ValueError("racing source does not use the full, common 32-rollout cap")
                    data = RacingSource(selected_plan(request, result), identifier(request), rollouts,
                                        result.failure_code)
                else:
                    if result.status != "infeasible":
                        raise ValueError("non-screened racing trial is missing its selected plan")
                    data = RacingSource(None, identifier(request), 0, result.failure_code)
            cells[gap][trial.candidate] = data
    for gap, entries in cells.items():
        if entries.keys() != catalog_designs:
            raise ValueError(f"racing source at gap {gap} does not cover exactly the delivery catalog")
    return cells


def _candidate_run(job):
    payload, gap, candidate, source = job
    mission = delivery_mission(payload_mass_kg=payload, gap_width_m=gap)
    row = {"candidate": candidate.to_dict(), "payload_mass_kg": payload, "gap_width_m": gap,
           "racing_source": asdict(source), "attempts": []}
    evaluator = DeliveryTaskEvaluator()
    plan = source.plan or FlightPlan()
    settings = DeliverySettings(plan, source_request_id=source.request_id)
    try:
        request = build_delivery_request(candidate, mission, bench_catalog(), settings)
    except BuildError as exc:
        return {**row, "stage": "build", "failure_code": exc.code, "failure_message": str(exc),
                "physics_rollouts": 0}

    if any(value > 0 for value in delivery_violations(request, settings).values()):
        result = evaluator.evaluate(request)
        row["attempts"].append({"pace_multiplier": None, "request": request.to_dict(), "result": result.to_dict()})
        return {**row, "stage": "screen", "failure_code": result.failure_code, "physics_rollouts": 0}
    if source.plan is None:
        return {**row, "stage": "missing_source", "failure_code": "NO_RACING_TRANSFER_PLAN",
                "physics_rollouts": 0}

    for factor in PACE_MULTIPLIERS:
        if factor != 1.:
            slowed = replace(plan, reference_lap_time_s=plan.reference_lap_time_s * factor)
            request = build_delivery_request(candidate, mission, bench_catalog(), replace(settings, plan=slowed))
        result = evaluator.evaluate(request)
        validate_response(request, result)
        row["attempts"].append({"pace_multiplier": factor, "request": request.to_dict(), "result": result.to_dict()})
    successes = [a for a in row["attempts"] if a["result"]["metrics"]["success"]]
    selected = min(successes, key=_score, default=None)
    return {**row, "stage": "evaluate", "selected_pace_multiplier": selected["pace_multiplier"] if selected else None,
            "physics_rollouts": evaluator.physics_rollouts}


def _score(attempt):
    metrics = attempt["result"]["metrics"]
    candidate = attempt["request"]["vehicle"]["components"]
    return (metrics["time_s"], metrics["energy_wh"],
            candidate["propulsion_pair_id"], candidate["battery_id"], candidate["frame_id"],
            attempt["pace_multiplier"])


def _selected_attempt(row):
    multiplier = row.get("selected_pace_multiplier")
    return next((a for a in row["attempts"] if a["pace_multiplier"] == multiplier), None) if multiplier else None


def _attempt_summary(attempt):
    if attempt is None:
        return None
    result = attempt["result"]
    outcome = DeliveryOutcome.from_json(result["diagnostics"]["outcome"])
    return {"metrics": result["metrics"], "candidate": attempt["request"]["vehicle"]["components"],
            "request_id": result["provenance"]["request_id"], "pace_multiplier": attempt["pace_multiplier"],
            "reserve_margin_wh": outcome.reserve_margin_wh,
            "gate_2_conservative_margin_m": next(e.gate_clearance_m for e in outcome.events if e.name == "gate_2"),
            "event_times_s": {e.name: e.time_s for e in outcome.events}}


def _save_replay(attempt, path):
    request = EvaluationRequest.from_dict(attempt["request"])
    result = EvaluationResult.from_dict(attempt["result"])
    artifact = replay_delivery(request, result)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(artifact.to_json() + "\n")
    return artifact


def run_study(output: Path, source: Path, *, payload: float = .3, gaps: tuple[float, ...] = (.43, .5),
              workers: int = 1, plots: bool = False) -> dict:
    if not gaps or len(gaps) != len(set(gaps)) or payload <= 0 or not 1 <= workers <= 8:
        raise ValueError("provide positive payload, unique gaps and 1–8 workers")
    for gap in gaps:
        delivery_mission(payload_mass_kg=payload, gap_width_m=gap)
    cell_sources = load_racing_trials(source, payload, gaps)
    output.mkdir(parents=True, exist_ok=False)
    runtime = runtime_provenance()
    with source.open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "study_id": "centered-rigid-delivery-transfer-v1", "backend": BACKEND, "fidelity": FIDELITY,
        "execution_state": "running", "source_archive": str(source), "source_sha256": source_sha,
        "execution_provenance": runtime, "catalog": bench_catalog().to_dict(),
        "fixed_hardware": FIXED_HARDWARE.to_dict(), "pace_multipliers": list(PACE_MULTIPLIERS),
        "design_policy": "Full catalog per cell. Transfer each design's 32-rollout racing plan, then compare three delivery paces",
        "ranking": "Minimum complete mission time, then full mission energy and catalog IDs",
        "payload_mass_kg": payload, "cells": [], "replay_rollouts": 0,
    }
    write_json(output / "manifest.json", report)
    write_json(output / "catalog_sources.json", bench_manifest())
    jobs = [(payload, gap, candidate, trial) for gap in sorted(gaps) for candidate, trial in cell_sources[gap].items()]
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        rows = []
        with (output / "trials.jsonl").open("w", encoding="utf-8") as stream:
            for row in (pool.map(_candidate_run, jobs) if pool is not None else map(_candidate_run, jobs)):
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                stream.flush()
                rows.append(row)

        for gap in sorted(gaps):
            cell = [row for row in rows if row["gap_width_m"] == gap]
            tested = [row for row in cell if row["stage"] == "evaluate"]
            feasible = [attempt for row in tested if (attempt := _selected_attempt(row)) is not None]
            exact = [row["attempts"][0] for row in tested if row["attempts"][0]["result"]["metrics"]["success"]]
            winner = min(feasible, key=_score, default=None)
            baseline_row = next(row for row in cell if row["candidate"] == FIXED_HARDWARE.to_dict())
            baseline = _selected_attempt(baseline_row)
            summary = {
                "gap_width_m": gap, "candidate_count": len(cell), "flight_admitted_count": len(tested),
                "known_outcomes": not any(row["stage"] == "missing_source" for row in cell)
                and all(a["result"]["status"] not in ("failed", "timeout") for row in tested for a in row["attempts"]),
                "race_source_rollouts": sum(row["racing_source"]["physics_rollouts"] for row in cell),
                "delivery_rollouts": sum(row["physics_rollouts"] for row in cell),
                "case_stages": dict(Counter(row["stage"] for row in cell)),
                "exact_transfer_successes": len(exact), "adjusted_pace_successes": len(feasible),
                "transfer_failure_counts": dict(Counter(row["attempts"][0]["result"]["failure_code"] for row in tested
                                                        if row["attempts"][0]["result"]["failure_code"])),
                "winner": _attempt_summary(winner), "fixed": _attempt_summary(baseline),
                "exact_transfer_winner": _attempt_summary(min(exact, key=_score, default=None)),
            }
            for label, attempt in (("winner", winner), ("fixed", baseline)):
                if attempt is not None:
                    name = f"{label}_{gap:g}m.json.gz"
                    artifact = _save_replay(attempt, output / name)
                    summary[label]["replay"] = name
                    report["replay_rollouts"] += 1
                    if plots and label == "winner":
                        plot_flight(artifact, output / f"delivery_{gap:g}m")
            report["cells"].append(summary)
            write_json(output / "manifest.json", report)
        report["execution_state"] = "complete"
        report["race_source_rollouts"] = sum(cell["race_source_rollouts"] for cell in report["cells"])
        report["delivery_rollouts"] = sum(cell["delivery_rollouts"] for cell in report["cells"])
        report["execution_provenance_end"] = runtime_provenance()
        report["source_files_changed_during_run"] = (
            runtime["code_sha256"] != report["execution_provenance_end"]["code_sha256"])
    except BaseException as exc:
        report["execution_state"] = "failed"
        report["execution_error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        write_json(output / "manifest.json", report)
    return report


def plot_flight(artifact, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    mission = artifact.request.mission
    width = track_profile(mission.environment_id).bottleneck_inner_m
    _, track = track_profile(mission.environment_id).build()
    events = {event.name: event for event in artifact.outcome.events}
    attached = events["payload_attached"].time_s
    detached = events["payload_detached"].time_s
    telemetry = artifact.outcome.trajectory
    positions = np.array([sample.position_m for sample in telemetry])
    energy = np.array([sample.energy_wh for sample in telemetry])
    time = np.array([sample.time_s for sample in telemetry])
    speeds = np.array([np.linalg.norm(sample.velocity_m_s) for sample in telemetry])
    phase_color = ("#4a5ba8", "#ca5a20", "#177969")
    fig, (xy, timing) = plt.subplots(1, 2, figsize=(12.8, 5.7), layout="constrained",
                                     gridspec_kw={"width_ratios": [1.11, 1]})
    fig.suptitle(f"Simulated pickup, delivery and return  ·  {mission.payload_mass_kg*1000:g} g / {width:g} m opening",
                 fontsize=16, fontweight="bold")
    for mask, label, color in zip(
        (time <= attached, (attached <= time) & (time <= detached), detached <= time),
        ("Pickup approach", "Loaded carry", "Unloaded return"), phase_color,
    ):
        xy.plot(*positions[mask, :2].T, lw=2, label=label, color=color)
        timing.plot(time[mask], speeds[mask], lw=1.7, color=color)
    for i, gate in enumerate(track.gates):
        normal = np.array([-np.sin(gate.yaw), np.cos(gate.yaw)])
        left = np.asarray(gate.pos[:2]) - gate.inner / 2 * normal
        right = np.asarray(gate.pos[:2]) + gate.inner / 2 * normal
        xy.plot(*np.array([left, right]).T, lw=3.5, color="#293145" if i == 2 else "#9aa2b2")
        xy.annotate(f"{i}", right, xytext=(8, 5), textcoords="offset points", fontweight="bold")
        timing.axvline(events[f"gate_{i}"].time_s, color="#c4c9d0", lw=.8, zorder=0)
    stations = ((PICKUP, "Pickup", (-10, 7), "right"),
                (events["payload_detached"].position_m, "Delivery", (8, 8), "left"),
                (HOME, "Home", (8, -13), "left"))
    for (x, y, _), label, offset, align in stations:
        xy.scatter(x, y, color="#293145", s=22, zorder=5)
        xy.annotate(label, (x, y), xytext=offset, textcoords="offset points", ha=align,
                    fontsize=10, fontweight="bold")
    xy.set(xlabel="x [m]", ylabel="y [m]", aspect="equal", title="Actual flight path and ordered gate crossings")
    xy.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncols=3, fontsize=8.5, frameon=False)
    for start, end, label in (
        ("pickup_dwell_started", "payload_attached", "Pickup\ndwell"),
        ("delivery_dwell_started", "payload_detached", "Dropoff\ndwell"),
        ("home_dwell_started", "mission_complete", "Home\ndwell"),
    ):
        low, high = events[start].time_s, events[end].time_s
        timing.axvspan(low, high, color="#e8edf4", zorder=-1)
        timing.text((low+high)/2, .96, label, transform=timing.get_xaxis_transform(), va="top",
                    ha="center", fontsize=8.5)
    timing.set(xlabel="Full mission time [s]", ylabel="Speed [m/s]",
               ylim=(0, max(speeds) * 1.21), title="Dwell acceptance and battery use")
    battery = timing.twinx()
    battery.plot(time, energy, color="#293145", lw=1.5, linestyle="--", label="Estimated energy")
    battery.set(ylabel="Cumulative estimated energy [Wh]", ylim=(0, energy[-1] * 1.26))
    battery.legend(loc="upper left", bbox_to_anchor=(0, .87), frameon=False, fontsize=9)
    for axes in (xy, timing):
        axes.grid(color="#eaedf2", lw=.7)
        axes.set_axisbelow(True)
    fig.savefig(f"{output}.png", dpi=170)
    fig.savefig(f"{output}.svg")
    plt.close(fig)


def run_holdouts(nominal: Path, output: Path) -> dict:
    """Re-evaluate the nominal narrow-gap plans on three untouched variants."""
    variants = ("smaller_opening", "heavier_cargo", "stricter_dwell")
    evaluator = DeliveryTaskEvaluator()
    report = {"execution_provenance": runtime_provenance(), "source": str(nominal), "trials": [],
              "scope": "Deterministic one-factor transfer checks for the nominal 300 g / 0.43 m pair"}
    for role in ("winner", "fixed"):
        artifact = load_delivery_artifact(nominal / f"{role}_0.43m.json.gz")
        request = artifact.request
        if request.mission.payload_mass_kg != .3 or request.mission.environment_id != gap_environment_id(.43):
            raise ValueError("holdouts require nominal 300 g / 0.43 m replays")
        settings = parse_settings(request)
        for variant in variants:
            if variant == "smaller_opening":
                mission = replace(request.mission, environment_id=gap_environment_id(.41))
                case_settings = settings
            elif variant == "heavier_cargo":
                mission = replace(request.mission, payload_mass_kg=.35)
                case_settings = settings
            else:
                mission = request.mission
                case_settings = replace(settings, dwell_s=2.5, position_tolerance_m=.15,
                                        speed_tolerance_m_s=.15)
            case = build_delivery_request(request.vehicle.components, mission, bench_catalog(), case_settings)
            result = evaluator.evaluate(case)
            validate_response(case, result)
            report["trials"].append({"variant": variant, "role": role, "request": case.to_dict(),
                                     "result": result.to_dict(), "nominal_request_id": identifier(request)})
    report["physics_rollouts"] = evaluator.physics_rollouts
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "holdouts.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--payload", type=float, default=.3)
    parser.add_argument("--gaps", type=float, nargs="+", default=[.43, .5])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--holdout-from", type=Path, help="run three no-retuning checks from existing 0.43 m replays")
    args = parser.parse_args()
    try:
        if args.holdout_from:
            report = run_holdouts(args.holdout_from, args.output)
            print(json.dumps([{key: row[key] for key in ("variant", "role")} | row["result"]["metrics"]
                              | {"failure_code": row["result"]["failure_code"]} for row in report["trials"]], indent=2))
        else:
            report = run_study(args.output, args.source, payload=args.payload, gaps=tuple(args.gaps),
                               workers=args.workers, plots=args.plots)
            print(json.dumps(report["cells"], indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
