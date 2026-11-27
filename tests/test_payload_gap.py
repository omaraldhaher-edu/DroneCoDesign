from dataclasses import replace
import json
import subprocess
import sys

import pytest

pytest.importorskip("numpy")

from task2drone.tracks import gap_environment_id, track_profile
from task2drone.adapters.mujoco import BACKEND, FIDELITY, RaceSettings, create_sim, race_mission
from task2drone.bench import bench_catalog
from task2drone.catalog import build_vehicle
from task2drone.models import CandidateDesign, EvaluationRequest, EvaluationResult, Metrics
from task2drone.payload_gap import run_sweep
from task2drone.provenance import provenance


def test_width_identity_is_lossless_and_reconstructs_physical_geometry():
    widths = (.43, .43000001)
    ids = [gap_environment_id(width) for width in widths]
    assert ids[0] != ids[1]
    for width, environment in zip(widths, ids):
        profile = track_profile(environment)
        path, track = profile.build()
        assert track.gates[2].inner == width
        assert all(g.inner == 1.5 for i, g in enumerate(track.gates) if i != 2)
        assert path.ax == 6. and path.ay == 3.
        assert track_profile(type(profile).from_json(profile.to_json()).environment_id) == profile
    for width in (0., -.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            gap_environment_id(width)
    for text in ("technical_gap_v1:nan", "technical_gap_v1:-0.1", "technical_gap_v1:0.4300"):
        with pytest.raises(ValueError):
            track_profile(text)


class FastEvaluator:
    physics_rollouts = 0

    def evaluate(self, request):
        v = request.vehicle
        # Test seam only, not a flight model. One cell fails every actual task.
        success = request.mission.payload_mass_kg < .1
        return EvaluationResult(
            status="ok", metrics=Metrics(v.cost_usd, v.total_mass_kg, success,
                                         8. + v.total_mass_kg, .1),
            constraint_violations={"mission.test": float(not success)}, provenance=provenance(request),
            failure_code=None if success else "TEST_TASK_FAILURE",
            failure_message=None if success else "Test mission failure",
        )


class UnknownEvaluator(FastEvaluator):
    def evaluate(self, request):
        result = super().evaluate(request)
        return replace(result, status="timeout", metrics=replace(result.metrics, success=False),
                       failure_code="TEST_TIMEOUT", failure_message="Outcome unknown")


class MixedUnknown(FastEvaluator):
    def evaluate(self, request):
        return (super().evaluate(request) if "1700" in request.vehicle.components.propulsion_pair_id
                else UnknownEvaluator().evaluate(request))


class BrokenEvaluator(FastEvaluator):
    def evaluate(self, request):
        if request.mission.payload_mass_kg > .1:
            raise RuntimeError("Test worker failure")
        return super().evaluate(request)


def test_exhaustive_cells_keep_empty_distinct_from_unknown_and_record_ties(tmp_path):
    report = run_sweep(tmp_path / "map", payloads_kg=(0., .3, 1.), gaps_m=(.3, .7),
                       settings=RaceSettings(12, 12), evaluator_factory=FastEvaluator)
    assert len(report["cells"]) == 6
    assert all(cell["enumeration_complete"] for cell in report["cells"])
    feasible = next(c for c in report["cells"] if c["payload_mass_kg"] == 0 and c["gap_width_m"] == .7)
    assert feasible["status"] == "feasible" and feasible["optimality_proven"]
    assert feasible["near_optimal_count"] >= 1
    failed = next(c for c in report["cells"] if c["payload_mass_kg"] == .3 and c["gap_width_m"] == .7)
    assert failed["status"] == "infeasible" and failed["infeasibility_proven"]
    assert failed["failure_counts"]["TEST_TASK_FAILURE"] > 0
    mass_limited = next(c for c in report["cells"] if c["payload_mass_kg"] == 1 and c["gap_width_m"] == .7)
    assert mass_limited["backend_evaluations"] == 0 and mass_limited["best"] is None
    assert (tmp_path / "map" / "cells.csv").exists()
    unknown = run_sweep(tmp_path / "unknown", payloads_kg=(0.,), gaps_m=(.7,),
                        settings=RaceSettings(12, 12), evaluator_factory=UnknownEvaluator)["cells"][0]
    assert unknown["status"] == "unknown" and not unknown["infeasibility_proven"]
    incumbent = run_sweep(tmp_path / "mixed", payloads_kg=(0.,), gaps_m=(.7,),
                          settings=RaceSettings(12, 12), evaluator_factory=MixedUnknown)["cells"][0]
    assert incumbent["status"] == "feasible_unproven" and incumbent["best"] is not None
    assert not incumbent["optimality_proven"]


def test_validation_precedes_all_mutation_and_evaluation(tmp_path):
    for settings in ({"payloads_kg": (0., -.1)}, {"gaps_m": (.43, float("nan"))},
                     {"gaps_m": (.43, .43)}, {"workers": 0}, {"cost_budget_usd": -1}):
        out = tmp_path / "invalid"
        with pytest.raises(ValueError):
            run_sweep(out, evaluator_factory=FastEvaluator, **settings)
        assert not out.exists()


def test_parallel_cli_handles_static_empty_cells_without_physics(tmp_path):
    output = tmp_path / "workers"
    result = subprocess.run([sys.executable, "-m", "task2drone.payload_gap", "--payloads-kg", "1",
                             "--gaps-m", ".3", ".7", "--workers", "2", "--output", str(output)],
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "sweep.json").read_text())
    assert len(report["cells"]) == 2 and report["physics_rollouts"] == 0
    assert all(c["infeasibility_proven"] for c in report["cells"])


def test_worker_error_preserves_completed_cells_and_propagates(tmp_path):
    output = tmp_path / "partial"
    with pytest.raises(RuntimeError, match="worker failure"):
        run_sweep(output, payloads_kg=(0., .3), gaps_m=(.7,),
                  settings=RaceSettings(12, 12), evaluator_factory=BrokenEvaluator)
    report = json.loads((output / "sweep.json").read_text())
    assert report["execution_state"] == "failed" and len(report["cells"]) == 1
    assert report["execution_error"]["type"] == "RuntimeError"
    assert report["cells"][0]["status"] == "feasible"


def test_impossible_gap_is_known_static_failure_without_physics(tmp_path):
    cell = run_sweep(tmp_path / "too_narrow", payloads_kg=(0.,), gaps_m=(.3,),
                     settings=RaceSettings(12, 12))["cells"][0]
    assert cell["infeasibility_proven"] and cell["no_success_reason"] == "static_limits_only"
    assert cell["physics_rollouts"] == 0
    assert cell["positive_constraint_counts"]["static.gate_clearance_m"] > 0


def test_parameterized_gate_flies_and_replays_in_fresh_process(tmp_path):
    pytest.importorskip("mujoco")
    from task2drone.adapters.mujoco import MujocoTaskEvaluator
    from task2drone.evaluation import EvaluationService
    from task2drone.replay import save_winner, load_flight
    mission = race_mission(environment_id=gap_environment_id(.43), payload_mass_kg=.3)
    candidate = CandidateDesign("emax_2207_1700_hq5543", "tattu_2200_6s", "estimated_5in")
    service = EvaluationService(bench_catalog(), mission, MujocoTaskEvaluator(), max_evaluations=1,
                                backend=BACKEND, fidelity=FIDELITY,
                                inner_loop_settings=RaceSettings(12, 12).to_dict())
    trial = service.evaluate(candidate)
    assert trial.feasible
    path = save_winner(trial, tmp_path)
    artifact = load_flight(path)
    sim = create_sim(artifact.request, 12.)
    gate = sim.model.body("gate2").id
    first_bar = sim.model.body_geomadr[gate]
    assert sim.model.geom_pos[first_bar, 1] == pytest.approx((.43 + .08) / 2)
    checked = subprocess.run([sys.executable, "-m", "task2drone.replay", str(path), "--check"],
                             text=True, capture_output=True, timeout=30)
    assert checked.returncode == 0, checked.stderr


def test_collision_aperture_matches_nearby_requested_widths():
    mujoco = pytest.importorskip("mujoco")
    from sim.codesign_sim.drone_model import DroneDesign, build_mjcf
    observed = []
    for width in (.43, .43000001, .4301, .43011):
        _, track = track_profile(gap_environment_id(width)).build()
        model = mujoco.MjModel.from_xml_string(build_mjcf(DroneDesign(), track))
        geom = model.body_geomadr[model.body("gate2").id]
        opening = 2 * (model.geom_pos[geom, 1] - model.geom_size[geom, 1])
        assert opening == pytest.approx(width, abs=1e-14, rel=0)
        observed.append(opening)
    assert len(set(observed)) == 4


def test_parallel_failure_drains_and_accounts_for_later_successes(tmp_path, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor
    import task2drone.payload_gap as module

    class SlowSuccessBroken(BrokenEvaluator):
        def evaluate(self, request):
            if request.mission.payload_mass_kg == 0:
                time.sleep(.003)
            return super().evaluate(request)

    # Real Future completion ordering, cheap fake evaluations, no threaded MuJoCo.
    monkeypatch.setattr(module, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(module, "MujocoTaskEvaluator", SlowSuccessBroken)
    output = tmp_path / "parallel_failure"
    with pytest.raises(RuntimeError):
        run_sweep(output, payloads_kg=(.3, 0.), gaps_m=(.5, .7), workers=2,
                  settings=RaceSettings(12, 12), evaluator_factory=SlowSuccessBroken)
    report = json.loads((output / "sweep.json").read_text())
    assert report["execution_state"] == "failed"
    assert len(report["cells"]) == 2  # successes finishing after the first error
    assert len(report["failed_cells"]) == 2
    assert all(cell["payload_mass_kg"] == .3 for cell in report["failed_cells"])
    assert report["backend_evaluations"] == sum(cell["backend_evaluations"] for cell in report["cells"])
    assert report["billing_complete"] is False
