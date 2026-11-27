import numpy as np

from task2drone.cave import acquire
from task2drone.cave_perception import MeasuredMap
from task2drone.cave_world import CaveSpec, CaveWorld


def test_navigation_does_not_recognize_marker_even_when_in_view():
    world = CaveWorld.generate(CaveSpec())
    pose = world.target - np.array([1.4, 0, 0])
    measured = MeasuredMap(world.shape, world.resolution)
    observation = acquire(world, measured, pose, pose, "lidar_2d_thermal", "lightweight",
                          0., "forward", np.random.default_rng(0), .2)
    assert not observation["target_detected"]
    assert not observation["target_confirmed"]


def test_unneeded_thermal_preserves_range_and_odometry_draws():
    from task2drone.cave import NoiseStreams
    world = CaveWorld.generate(CaveSpec())
    pose = world.target - np.array([1.4, 0, 0])
    maps = []
    for bundle in ("lidar_2d", "lidar_2d_thermal"):
        streams = NoiseStreams(17)
        measured = MeasuredMap(world.shape, world.resolution)
        for offset in (0, .35, .7):
            p = pose + np.array([offset, 0, 0])
            obs = acquire(world, measured, p, p, bundle, "lightweight", 0.,
                          "forward", streams, .2)
            assert obs["imager_frames"] == 0
        maps.append((measured.evidence.copy(), streams.odometry.normal(size=4)))
    assert all(np.array_equal(a, b) for a, b in zip(*maps))


def test_reachable_map_cannot_select_island_or_cross_unknown():
    from task2drone.cave_navigation import ReachableMap
    measured = MeasuredMap((15, 9, 5), .35)
    measured.cells[2:6, 3:7, 2] = 0
    measured.cells[8:13, 3:7, 2] = 0
    reachable = ReachableMap(measured, (2, 4, 2), .1, planar=True)
    assert reachable.path((9, 4, 2)) == []
    path = reachable.path((5, 6, 2))
    assert path[0] == (2, 4, 2) and path[-1] == (5, 6, 2)
    assert all(measured.cells[cell] == 0 for cell in path)


def test_imager_coverage_stops_at_wall_and_respects_actual_yaw():
    from task2drone.cave_navigation import SearchCoverage
    measured = MeasuredMap((20, 11, 7), .35)
    measured.cells[:] = 0
    measured.cells[10, :, :] = 1
    coverage = SearchCoverage(measured)
    p = measured.center((6, 5, 3))
    coverage.observe(measured, p, 0., panoramic=False, range_m=4.)
    assert coverage.seen[8, 5, 3]
    assert not coverage.seen[13, 5, 3]
    assert not coverage.seen[4, 5, 3]
    coverage.observe(measured, p, np.pi, panoramic=False, range_m=4.)
    assert coverage.seen[4, 5, 3]


def test_subvoxel_recovery_uses_clearance_between_two_observed_cells():
    from task2drone.cave_navigation import refined_return
    measured = MeasuredMap((15, 12, 7), .35)
    measured.cells[:] = 1
    measured.cells[1:14, 2:10, 2:5] = 0
    measured.cells[6:9, 2:5, 2:5] = 1
    measured.cells[6:9, 7:10, 2:5] = 1
    start = (11, 5, 3)
    home = (2, 5, 3)
    from task2drone.cave_navigation import ReachableMap
    assert not ReachableMap(measured, start, .22, planar=True).path(home)
    route = refined_return(measured, measured.center(start), .22, [home, start])
    assert len(route) > 2
    assert np.allclose(route[-1], measured.center(home))
    assert any(np.isclose(position[1], 6*.35) for position in route)
    measured.cells[7, 5:7, 2:5] = 1
    assert not refined_return(measured, measured.center(start), .22, [home, start])


def test_frozen_behavior_requires_three_successes_and_charges_all_trials(monkeypatch):
    import json
    from task2drone import cave
    from task2drone.catalog import build_vehicle
    from task2drone.models import CandidateDesign, EvaluationRequest

    calls = []
    def flight(vehicle, spec, behavior, seed):
        calls.append((behavior, seed))
        # The fast behavior is lucky on only one draw. The slow forward proposal
        # succeeds at all three with distinct durations.
        complete = behavior.scan_strategy == "forward" and (behavior.cruise_m_s == .8 or seed == 0)
        duration = (10. + seed) if behavior.cruise_m_s == .8 else 1.
        return {"success": complete, "failure_code": None if complete else "TIME_LIMIT",
                "energy_wh": duration/20., "time_s":duration, "distance_m":1.}
    monkeypatch.setattr(cave, "run_cave", flight)
    spec = CaveSpec()
    mission = cave.cave_mission(spec)
    candidate = CandidateDesign("emax_2207_1900_dal5046", "tattu_1300_6s",
                                "estimated_5in~lidar_2d~lightweight")
    vehicle = build_vehicle(candidate, mission, cave.cave_catalog())
    request = EvaluationRequest(vehicle, mission, 0, cave.BACKEND, cave.FIDELITY, cave.cave_settings(spec))
    evaluator = cave.CaveTaskEvaluator()
    result = evaluator.evaluate(request)
    assert result.metrics.success and evaluator.rollouts == 12
    assert [seed for _, seed in calls] == [0,17,29]*4
    best = json.loads(result.diagnostics["selected_outcome"])
    assert best["successes"] == best["trials"] == 3
    assert best["behavior"]["cruise_m_s"] == .8
    assert best["time_s"] == (10.+27.+39.)/3
    assert [f["seed"] for f in best["per_seed"]] == [0,17,29]
    assert sum(t["trials"] for t in json.loads(result.diagnostics["inner_trials"])) == 12
