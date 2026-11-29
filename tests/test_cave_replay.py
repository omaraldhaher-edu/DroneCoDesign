"""Native verification of cave geometry and saved waypoint tracks."""

from dataclasses import asdict, replace
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from task2drone.cave import (
    BACKEND, FIDELITY, CaveBehavior, cave_catalog, cave_mission, cave_settings, run_cave,
)
from task2drone.catalog import build_vehicle
from task2drone.cave_replay import WaypointReference, load_artifact, merge_solid_voxels, verify_flight
from task2drone.cave_world import CaveSpec, CaveWorld
from task2drone.models import CandidateDesign, EvaluationRequest


@pytest.mark.parametrize("layout", ("branch", "vault", "maze"))
def test_merged_boxes_match_every_solid_voxel(layout):
    world = CaveWorld.generate(CaveSpec(layout=layout))
    boxes = list(merge_solid_voxels(world.solid))
    reconstructed = np.zeros(world.shape, dtype=int)
    for lo, hi in boxes:
        reconstructed[tuple(slice(a, b) for a, b in zip(lo, hi))] += 1
    np.testing.assert_array_equal(reconstructed, world.solid)
    assert len(boxes) < 500


def test_retimed_waypoints_keep_order_and_stop_continuously_at_corners():
    points = np.array([[1., 2., 3.], [1.35, 2., 3.], [1.35, 2., 3.7]])
    reference = WaypointReference(points)
    for time, waypoint in zip(reference.times_s, points):
        pos, vel, acc = reference(time)
        np.testing.assert_allclose(pos, waypoint)
        np.testing.assert_allclose(vel, 0., atol=1e-12)
        np.testing.assert_allclose(acc, 0., atol=1e-12)
        if time > 0:
            np.testing.assert_allclose(reference(time - 1e-7)[2], 0., atol=1e-5)
    midpoint, velocity, _ = reference(reference.times_s[1] / 2)
    np.testing.assert_allclose(midpoint, (points[0] + points[1]) / 2)
    assert 0. < velocity[0] <= .5


@pytest.fixture(scope="module")
def recorded_branch():
    spec = CaveSpec()
    behavior = CaveBehavior()
    mission = cave_mission(spec)
    vehicle = build_vehicle(
        CandidateDesign("emax_2207_1700_hq5543", "tattu_1050_6s", "estimated_5in~lidar_2d~lightweight"),
        mission, cave_catalog(),
    )
    request = EvaluationRequest(vehicle, mission, backend=BACKEND, fidelity=FIDELITY,
                                inner_loop_settings=cave_settings(spec))
    outcome = run_cave(vehicle, spec, behavior, request.seed, record=True)
    assert outcome["success"]
    return {"format": "task2drone-cave-flight-v1", "request": request.to_dict(),
            "spec": asdict(spec), "behavior": asdict(behavior), "outcome": outcome}


def _write_artifact(tmp_path, payload):
    path = tmp_path / "flight.json"
    path.write_text(json.dumps(payload))
    return path


def test_failed_fast_model_artifact_is_ineligible(recorded_branch, tmp_path):
    payload = {**recorded_branch, "outcome": {**recorded_branch["outcome"], "success": False}}
    with pytest.raises(ValueError, match="successful"):
        load_artifact(_write_artifact(tmp_path, payload))


def test_invalid_recorded_map_cannot_be_cast_into_free_space(recorded_branch,tmp_path):
    payload=json.loads(json.dumps(recorded_branch))
    payload["outcome"]["map_cells"][0][0][0]=.5
    with pytest.raises(ValueError,match="map"):
        load_artifact(_write_artifact(tmp_path,payload))


def test_native_branch_pilot_tracks_saved_estimates(recorded_branch, tmp_path):
    pytest.importorskip("mujoco")
    artifact = load_artifact(_write_artifact(tmp_path, recorded_branch))
    outcome = verify_flight(artifact)
    assert outcome.success, outcome.failure_code
    assert outcome.contact is None
    assert outcome.final_error_m <= .25
    assert outcome.final_speed_m_s <= .30
    assert 0 < outcome.energy_wh < artifact.request.vehicle.battery_energy_wh
    np.testing.assert_allclose(outcome.trajectory[-1][1:4],
                               recorded_branch["outcome"]["estimated_trajectory"][-1][1:4],
                               atol=.25)


def test_smooth_native_execution_is_faster_and_legacy_remains_available(recorded_branch,tmp_path):
    pytest.importorskip("mujoco")
    artifact=load_artifact(_write_artifact(tmp_path,recorded_branch))
    legacy=verify_flight(artifact,trajectory_mode="legacy")
    smooth=verify_flight(artifact,trajectory_mode="smooth")
    assert legacy.success and smooth.success
    assert smooth.time_s<legacy.time_s*.85
    assert smooth.contact is None
    assert smooth.fidelity!=legacy.fidelity
    assert smooth.reference_metrics["speed_bound_m_s"]<=.9+1e-9
    assert smooth.reference_metrics["acceleration_bound_m_s2"]<=1.2+1e-9


def test_search_route_tracks_corners_without_heading_snap():
    pytest.importorskip("mujoco")
    source=Path(__file__).resolve().parents[1]/"results/cave_v3/rescue_dark/winner_1.json"
    outcome=verify_flight(load_artifact(source))
    assert outcome.success and outcome.contact is None
    assert outcome.max_tracking_error_m<.025
    samples=np.asarray(outcome.trajectory)
    assert np.linalg.norm(samples[:,8:11],axis=1).max()<.95


def test_large_midflight_tracking_error_cannot_pass_on_endpoint_alone(monkeypatch):
    pytest.importorskip("mujoco")
    from sim.codesign_sim import tracking_controller
    original=tracking_controller.TrackingController
    def unslewed(model,design,**kwargs):return original(model,design)
    monkeypatch.setattr(tracking_controller,"TrackingController",unslewed)
    source=Path(__file__).resolve().parents[1]/"results/cave_v3/rescue_dark/winner_1.json"
    outcome=verify_flight(load_artifact(source))
    assert outcome.max_tracking_error_m>.5
    assert not outcome.success and outcome.failure_code=="TRACKING_LIMIT"


def test_native_contact_is_a_failure_even_when_source_is_marked_successful(recorded_branch, tmp_path):
    pytest.importorskip("mujoco")
    artifact = load_artifact(_write_artifact(tmp_path, recorded_branch))
    start = artifact.estimated_path[0]
    obstructed_route = np.array([start, (1.0, start[1], start[2] - 2.5, start[3])])
    outcome = verify_flight(replace(artifact, estimated_path=obstructed_route))
    assert outcome.failure_code == "COLLISION"
    assert not outcome.success
    assert outcome.contact is not None
    assert any(outcome.contact[key].startswith("rock_") for key in ("geom1", "geom2"))


def test_native_contact_is_current_after_one_implicit_integration_step(recorded_branch, tmp_path):
    mujoco = pytest.importorskip("mujoco")
    from task2drone.adapters.mujoco import vehicle_to_design
    from task2drone.cave_replay import _advance_physics, _cave_mjcf, _first_contact

    artifact = load_artifact(_write_artifact(tmp_path, recorded_branch))
    vehicle = artifact.request.vehicle
    design = vehicle_to_design(vehicle)
    solid = np.zeros((10, 10, 10), dtype=bool)
    solid[7, :, :] = True
    resolution = artifact.spec.resolution_m
    front_radius = design.motor_positions()[:, 0].max() + design.prop_radius
    start = (7 * resolution - front_radius - 0.0008, 1.575, 1.575)
    world = CaveWorld(artifact.spec, solid, start, start, start)
    model = mujoco.MjModel.from_xml_string(_cave_mjcf(vehicle, world)[0])
    data = mujoco.MjData(model)
    data.qvel[0] = 1.0
    mujoco.mj_forward(model, data)
    assert _first_contact(model, data) is None
    _advance_physics(mujoco, model, data)
    assert data.time == pytest.approx(model.opt.timestep)
    assert _first_contact(model, data) is not None
