from dataclasses import replace

import numpy as np
import pytest

from task2drone.cave_live import LiveSpec, generate_cave, ObservedVolume, ContinuousExplorer


def test_unknown_start_and_continuous_exploration_leg():
    volume = ObservedVolume((22, 22, 16), .35)
    assert np.all(volume.cells == -1)
    origin = np.array([2.13, 2.07, 2.83])
    planner = ContinuousExplorer(volume, origin, .22, planar=False, seed=2)
    assert planner.explore(origin, 0.) is None
    volume.cells[2:20, 2:20, 3:12] = 0
    bearing = np.array([.8, .45, -.35])
    path = planner.explore(origin, 0., bearing)
    assert len(path) >= 2
    delta = path[1] - path[0]
    assert np.count_nonzero(np.abs(delta) > 1e-3) == 3
    assert all(volume.certifies(np.array([a, b]), .22) for a, b in zip(path, path[1:]))


def test_seeded_shaft_has_lower_occluded_chamber():
    spec = LiveSpec("shaft", .01, 17)
    world = generate_cave(spec)
    assert world.start[2] - world.target[2] > 3.0
    assert not world.line_of_sight(world.start, world.target)
    assert not world.collides(world.start, .30)
    assert not world.collides(world.target, .30)
    assert np.array_equal(world.solid, generate_cave(spec).solid)
    assert not np.array_equal(world.solid, generate_cave(replace(spec, seed=18)).solid)


def test_native_shaft_inspection_uses_live_measurements_and_returns():
    pytest.importorskip("mujoco")
    from task2drone.cave import cave_catalog, cave_mission
    from task2drone.cave_live import BEHAVIORS, fly
    from task2drone.catalog import build_vehicle
    from task2drone.models import CandidateDesign

    spec = LiveSpec()
    candidate = CandidateDesign("emax_2207_1900_dal5046", "tattu_1300_6s",
                                "estimated_5in~depth_thermal~lightweight")
    vehicle = build_vehicle(candidate, cave_mission(spec), cave_catalog())
    result = fly(vehicle, spec, BEHAVIORS[1], 0, record=True)
    assert result["success"] and result["contact"] is None
    assert result["depth_m"] > 3.25
    assert result["diagonal_segments"] >= 5
    assert result["certified_segments"] >= result["plans"]
    assert result["planned"][0]["time_s"] > result["observations"][0]["capture_time_s"]
    assert result["observations"][0]["time_s"] > result["observations"][0]["capture_time_s"]
    assert [e["phase"] for e in result["events"]] == ["confirmed_target", "returned_to_entry"]


def test_terminal_truth_score_cannot_send_the_vehicle_back_into_flight(monkeypatch):
    pytest.importorskip("mujoco")
    from task2drone import cave_live
    from task2drone.cave import cave_catalog, cave_mission
    from task2drone.cave_live_study import FIXED
    from task2drone.catalog import build_vehicle

    spec = LiveSpec()
    vehicle = build_vehicle(FIXED, cave_mission(spec), cave_catalog())
    first = cave_live.fly(vehicle, spec, cave_live.BEHAVIORS[1], 0)
    scores = []

    def missed(*pose):
        scores.append(pose)
        return False

    monkeypatch.setattr(cave_live, "score_stopped_return", missed)
    result = cave_live.fly(vehicle, spec, cave_live.BEHAVIORS[1], 0)
    assert len(scores) == 1
    assert result["failure_code"] == "RETURN_POSE_MISS"
    assert result["time_s"] == first["time_s"] and result["plans"] == first["plans"]


def test_invalid_native_pose_retains_a_serializable_failure(monkeypatch):
    pytest.importorskip("mujoco")
    import json
    from task2drone import cave_live
    from task2drone.cave import cave_catalog, cave_mission
    from task2drone.cave_live_study import FIXED
    from task2drone.catalog import build_vehicle

    def invalid_step(mj, model, data):
        data.qpos[0] = np.nan
        data.time += model.opt.timestep

    monkeypatch.setattr(cave_live, "_advance_physics", invalid_step)
    spec = LiveSpec()
    vehicle = build_vehicle(FIXED, cave_mission(spec), cave_catalog())
    result = cave_live.fly(vehicle, spec, cave_live.BEHAVIORS[1], 0, record=True)
    assert result["failure_code"] == "INVALID_STATE"
    assert result["odometry_error_m"] is None
    json.dumps(result, allow_nan=False)
