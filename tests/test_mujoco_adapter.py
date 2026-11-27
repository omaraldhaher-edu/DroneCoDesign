"""Behavioral contracts for the real simulator integration (MuJoCo optional)."""

import importlib
from dataclasses import replace

import pytest

pytest.importorskip("numpy")

from task2drone.catalog import build_vehicle, synthetic_catalog
from task2drone.models import CandidateDesign, EvaluationRequest, MissionSpec


def test_resolved_physics_survive_mapping_into_mujoco():
    adapter = importlib.import_module("task2drone.adapters.mujoco")
    mujoco = pytest.importorskip("mujoco")
    vehicle = build_vehicle(CandidateDesign("pair_eco", "battery_4s", "frame_small"),
                            MissionSpec("racing", "test"), synthetic_catalog())
    design = adapter.vehicle_to_design(vehicle)
    assert design.total_mass == pytest.approx(0.96)
    assert design.max_thrust == 4.0
    assert design.arm_length == 0.13
    assert design.prop_radius == 0.0635
    model = mujoco.MjModel.from_xml_string(adapter.vehicle_mjcf(vehicle))
    body = model.body("quad").id
    assert model.body_mass[body] == pytest.approx(0.96)
    assert sorted(model.body_inertia[body]) == pytest.approx([0.003591, 0.003591, 0.006126])


def test_rendered_gate_planes_match_the_track_yaw_in_radians():
    mujoco = pytest.importorskip("mujoco")
    import math
    from sim.codesign_sim.drone_model import DroneDesign, build_mjcf
    from sim.codesign_sim.track import Figure8
    track = Figure8().track()
    model = mujoco.MjModel.from_xml_string(build_mjcf(DroneDesign(), track))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body = model.body("gate1").id
    normal = data.xmat[body].reshape(3, 3)[:, 0]
    # MJCF writes gate angles to six significant digits.
    assert list(normal) == pytest.approx([math.cos(track.gates[1].yaw), math.sin(track.gates[1].yaw), 0], abs=1e-5)


def test_ordered_gate_lap_uses_interpolated_crossings_and_energy():
    adapter = importlib.import_module("task2drone.adapters.mujoco")
    from sim.codesign_sim.drone_model import Gate
    tracker = adapter.GateRaceTracker([Gate((0, 0, 1), 0), Gate((2, 0, 1), 0)], clearance_m=0.1)
    tracker.update((-1, 0, 1), (1, 0, 1), 0, 2, 0, 2)
    tracker.update((1, 0, 1), (3, 0, 1), 2, 4, 2, 4)
    assert tracker.lap_time_s is None  # Passing every gate once is not a full timed lap.
    tracker.update((-1, 0, 1), (1, 0, 1), 10, 12, 10, 12)
    assert tracker.lap_time_s == pytest.approx(10.0)
    assert tracker.lap_energy_wh == pytest.approx(10.0)
    assert [index for _, index in tracker.passed] == [0, 1, 0]


def test_gate_aperture_is_checked_in_the_rotated_gate_frame():
    adapter = importlib.import_module("task2drone.adapters.mujoco")
    from sim.codesign_sim.drone_model import Gate
    import math
    # At yaw 45 degrees, this lateral offset has global components < 0.75,
    # but exceeds the gate's actual half-width in its own frame.
    gate = Gate((0, 0, 1), math.pi / 4)
    tracker = adapter.GateRaceTracker([gate], clearance_m=0.0)
    a = math.sqrt(0.5)
    tracker.update((-1.8*a, -0.2*a, 1), (0.2*a, 1.8*a, 1), 0, 1, 0, 0)
    assert not tracker.passed


def test_airframe_must_fit_and_wrong_order_cannot_complete_a_lap():
    adapter = importlib.import_module("task2drone.adapters.mujoco")
    from sim.codesign_sim.drone_model import Gate
    tracker = adapter.GateRaceTracker([Gate((0, 0, 1), 0), Gate((2, 0, 1), 0)], clearance_m=0.2)
    tracker.update((-1, 0.6, 1), (1, 0.6, 1), 0, 1, 0, 0)
    assert not tracker.passed
    tracker = adapter.GateRaceTracker([Gate((0, 0, 1), 0), Gate((2, 0, 1), 0)])
    tracker.update((1, 0, 1), (3, 0, 1), 0, 1, 0, 0)
    assert tracker.failure_code == "GATE_ORDER"
    assert tracker.lap_time_s is None


def test_flight_catalog_and_estimated_power_have_explicit_units():
    adapter = importlib.import_module("task2drone.adapters.mujoco")
    from task2drone.catalog import flight_catalog
    vehicle = build_vehicle(CandidateDesign("pair_5in", "battery_light", "frame_compact"),
                            adapter.race_mission(), flight_catalog())
    assert vehicle.total_mass_kg == pytest.approx(0.60)
    assert adapter.estimated_power_w(vehicle, [0, 0, 0, 0]) == 8.0
    assert adapter.estimated_power_w(vehicle, [9, 9, 9, 9]) == 728.0


def test_simulator_adapter_implements_the_existing_evaluator_protocol():
    adapter = importlib.import_module("task2drone.adapters.mujoco")
    from task2drone.evaluator import TaskEvaluator
    assert isinstance(adapter.MujocoTaskEvaluator(), TaskEvaluator)


def test_mujoco_evaluator_flies_a_complete_ordered_lap():
    pytest.importorskip("mujoco")
    adapter = importlib.import_module("task2drone.adapters.mujoco")
    from task2drone.catalog import flight_catalog
    from task2drone.evaluation import validate_response
    mission = adapter.race_mission()
    vehicle = build_vehicle(CandidateDesign("pair_5in", "battery_light", "frame_compact"), mission, flight_catalog())
    request = EvaluationRequest(vehicle, mission, backend=adapter.BACKEND, fidelity=adapter.FIDELITY,
                                inner_loop_settings={"min_lap_time_s": 13, "max_lap_time_s": 13})
    evaluator = adapter.MujocoTaskEvaluator()
    result = evaluator.evaluate(request)
    validate_response(request, result)
    assert result.status == "ok" and result.metrics.success, result.to_json()
    assert 10 < result.metrics.time_s < 16
    assert 0 < result.metrics.energy_wh < 2
    assert result.diagnostics["energy_model"] == "synthetic_actuator_power_estimate_v1"
    import json
    assert [index for _, index in json.loads(result.diagnostics["selected_flight"])["gates_passed"]] == [0, 1, 2, 3, 4, 5, 0]
    assert evaluator.evaluate(request).to_json() == result.to_json()


def test_evaluator_validates_mission_settings_and_reports_timeout():
    pytest.importorskip("mujoco")
    adapter = importlib.import_module("task2drone.adapters.mujoco")
    from task2drone.catalog import flight_catalog
    mission = adapter.race_mission()
    vehicle = build_vehicle(CandidateDesign("pair_5in", "battery_light", "frame_compact"), mission, flight_catalog())
    request = EvaluationRequest(vehicle, mission, backend=adapter.BACKEND, fidelity=adapter.FIDELITY)
    with pytest.raises(ValueError, match="environment"):
        adapter.MujocoTaskEvaluator().evaluate(replace(request, mission=replace(mission, environment_id="unknown")))
    with pytest.raises(ValueError, match="settings"):
        adapter.MujocoTaskEvaluator().evaluate(replace(request, inner_loop_settings={"unknown": 1}))
    result = adapter.MujocoTaskEvaluator().evaluate(replace(request, inner_loop_settings={"max_wall_time_s": 1e-9}))
    assert result.status == "timeout" and not result.metrics.success
    assert result.failure_code == "ROLLOUT_TIMEOUT"


def test_insufficient_propeller_clearance_is_rejected_before_flight():
    adapter = importlib.import_module("task2drone.adapters.mujoco")
    from task2drone.catalog import flight_catalog
    import math
    mission = adapter.race_mission()
    vehicle = build_vehicle(CandidateDesign("pair_5in", "battery_light", "frame_compact"), mission, flight_catalog())
    vehicle = replace(vehicle, propeller_diameter_m=math.sqrt(2) * vehicle.arm_length_m - 0.001)
    request = EvaluationRequest(vehicle, mission, backend=adapter.BACKEND, fidelity=adapter.FIDELITY,
                                inner_loop_settings={"min_lap_time_s": 13, "max_lap_time_s": 13})
    result = adapter.MujocoTaskEvaluator().evaluate(request)
    assert result.status == "infeasible"
    assert result.failure_code == "PROPELLER_CLEARANCE"
    assert result.constraint_violations["static.propeller_clearance_m"] == pytest.approx(0.004)
    assert "rollouts" not in result.diagnostics


def test_deadline_failure_does_not_become_a_successful_numeric_reward():
    pytest.importorskip("mujoco")
    adapter = importlib.import_module("task2drone.adapters.mujoco")
    from task2drone.catalog import flight_catalog
    mission = replace(adapter.race_mission(), max_time_s=0.1)
    vehicle = build_vehicle(CandidateDesign("pair_5in", "battery_light", "frame_compact"), mission, flight_catalog())
    request = EvaluationRequest(vehicle, mission, backend=adapter.BACKEND, fidelity=adapter.FIDELITY,
                                inner_loop_settings={"min_lap_time_s": 13, "max_lap_time_s": 13})
    result = adapter.MujocoTaskEvaluator().evaluate(request)
    assert result.status == "ok" and not result.metrics.success
    assert result.failure_code and any(g > 0 for g in result.constraint_violations.values())


def test_cache_hits_do_not_count_as_new_physics_rollouts():
    pytest.importorskip("mujoco")
    adapter = importlib.import_module("task2drone.adapters.mujoco")
    from task2drone.catalog import flight_catalog
    from task2drone.evaluation import EvaluationService
    evaluator = adapter.MujocoTaskEvaluator()
    service = EvaluationService(flight_catalog(), adapter.race_mission(), evaluator,
                                max_evaluations=1, backend=adapter.BACKEND, fidelity=adapter.FIDELITY,
                                inner_loop_settings={"min_lap_time_s": 13, "max_lap_time_s": 13})
    candidate = CandidateDesign("pair_5in", "battery_light", "frame_compact")
    service.evaluate(candidate)
    assert evaluator.physics_rollouts == 1
    assert service.evaluate(candidate).cache_hits == 1
    assert evaluator.physics_rollouts == 1
