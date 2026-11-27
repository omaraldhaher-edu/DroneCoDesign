"""Regressions from independent integration review, exercising real boundaries."""

import json
import math
import sys
from dataclasses import replace

import pytest

pytest.importorskip("numpy")
mujoco = pytest.importorskip("mujoco")
import numpy as np

from task2drone.adapters import mujoco as adapter
from task2drone.catalog import build_vehicle, flight_catalog
from task2drone.models import CandidateDesign, EvaluationRequest
from task2drone import replay


@pytest.fixture
def request_for_winner():
    mission = adapter.race_mission()
    vehicle = build_vehicle(CandidateDesign("pair_5in", "battery_long", "frame_compact"), mission, flight_catalog())
    return EvaluationRequest(vehicle, mission, backend=adapter.BACKEND, fidelity=adapter.FIDELITY,
                             inner_loop_settings={"min_lap_time_s": 5, "max_lap_time_s": 5})


def test_energy_cutoff_does_not_charge_motion_after_interpolated_finish(request_for_winner):
    # Independently measured bound: finish at 0.476620354 Wh, physics-step end
    # at 0.476694414 Wh. The available energy lies between those two instants.
    usable = 0.476657384
    vehicle = replace(request_for_winner.vehicle, battery_energy_wh=usable / 0.9)
    result = adapter.MujocoTaskEvaluator().evaluate(replace(request_for_winner, vehicle=vehicle))
    assert result.metrics.success, result.failure_code
    selected = json.loads(result.diagnostics["selected_flight"])
    assert selected["flight_energy_wh"] <= usable
    assert result.constraint_violations["mission.energy_wh"] <= 0


def test_propeller_strikes_are_physical_contacts(request_for_winner):
    sim = adapter.create_sim(request_for_winner, 5)
    gate = sim.track.gates[1]
    normal = np.array([math.cos(gate.yaw), math.sin(gate.yaw), 0])
    lateral = np.array([-math.sin(gate.yaw), math.cos(gate.yaw), 0])
    sim.data.qpos[:3] = np.asarray(gate.pos) - 0.17 * normal + 0.63 * lateral
    sim.data.qpos[3:7] = [1, 0, 0, 0]
    mujoco.mj_forward(sim.model, sim.data)
    assert sim.data.ncon > 0  # Motors/body clear; a propeller clips the gate bar.


def test_numerical_failure_in_a_sibling_pace_leaves_grid_result_unknown(request_for_winner, monkeypatch):
    original = adapter.run_flight

    def faulty_solver(request, pace, **kwargs):
        if pace == 6:
            return adapter.FlightOutcome(6, False, None, None, 0, 0,
                                         "INVALID_STATE", "Known numerical solver failure", [])
        return original(request, pace, **kwargs)

    monkeypatch.setattr(adapter, "run_flight", faulty_solver)
    request = replace(request_for_winner, inner_loop_settings={"min_lap_time_s": 5, "max_lap_time_s": 6, "lap_time_step_s": 1})
    result = adapter.MujocoTaskEvaluator().evaluate(request)
    assert result.status == "failed"
    assert not result.metrics.success and result.failure_code == "INVALID_STATE"


def test_nonfinite_motor_state_is_a_structured_failure(request_for_winner, monkeypatch):
    sim = adapter.create_sim(request_for_winner, 5)
    original = sim.step

    def invalid_step():
        original()
        sim.data.act[:] = float("nan")

    monkeypatch.setattr(sim, "step", invalid_step)
    monkeypatch.setattr(adapter, "create_sim", lambda request, pace: sim)
    request = replace(request_for_winner, inner_loop_settings={**request_for_winner.inner_loop_settings,
                                                              "max_wall_time_s": 1.0})
    result = adapter.MujocoTaskEvaluator().evaluate(request)
    assert result.status == "failed" and result.failure_code == "INVALID_STATE"
    assert result.metrics.energy_wh is None or math.isfinite(result.metrics.energy_wh)


@pytest.fixture(scope="module")
def saved_flight(tmp_path_factory):
    mission = adapter.race_mission()
    vehicle = build_vehicle(CandidateDesign("pair_5in", "battery_long", "frame_compact"), mission, flight_catalog())
    request = EvaluationRequest(vehicle, mission, backend=adapter.BACKEND, fidelity=adapter.FIDELITY,
                                inner_loop_settings={"min_lap_time_s": 5, "max_lap_time_s": 5})
    result = adapter.MujocoTaskEvaluator().evaluate(request)
    outcome = adapter.run_flight(request, 5, record=True)
    path = tmp_path_factory.mktemp("replay") / "flight.json"
    path.write_text(replay.FlightArtifact(request, result, outcome).to_json())
    return path


@pytest.mark.parametrize("change", [
    {"lap_energy_wh": 1000}, {"gates_passed": []},
    {"failure_code": "COLLISION"}, {"flight_energy_wh": 1000},
])
def test_replay_rejects_contradictory_outcome(saved_flight, tmp_path, change):
    data = json.loads(saved_flight.read_text())
    data["outcome"].update(change)
    path = tmp_path / "contradictory.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="outcome|energy|flight"):
        replay.load_flight(path)


def test_replay_enforces_the_same_runtime_version(saved_flight, monkeypatch):
    artifact = replay.load_flight(saved_flight)
    monkeypatch.setattr(mujoco, "__version__", "unsupported")
    with pytest.raises(ValueError, match="MuJoCo 4.0.0"):
        replay.create_replay_sim(artifact)


def test_linux_video_selects_egl_before_simulator_construction(saved_flight, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    # Track absence too, so production's setdefault is undone for later tests.
    monkeypatch.setenv("MUJOCO_GL", "temporary-test-value")
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.setattr(sys, "argv", ["replay", str(saved_flight), "--video", "unused.mp4", "--check"])
    original = replay.create_replay_sim

    def checked_create(artifact):
        import os
        selected_backend = os.environ.get("MUJOCO_GL")
        assert selected_backend == "egl"
        return original(artifact)

    monkeypatch.setattr(replay, "create_replay_sim", checked_create)
    replay.main()
