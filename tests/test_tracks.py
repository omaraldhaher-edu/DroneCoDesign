from dataclasses import replace
import math

import pytest

pytest.importorskip("numpy")
from task2drone.adapters import mujoco as adapter
from task2drone.bench import bench_catalog
from task2drone.catalog import build_vehicle
from task2drone.models import CandidateDesign, EvaluationRequest
from task2drone.tracks import track_profile


def request(environment="technical_figure8_v1", payload=0, pair="emax_2207_1700_hq5543", frame="estimated_5in"):
    mission = adapter.race_mission(environment_id=environment, payload_mass_kg=payload)
    v = build_vehicle(CandidateDesign(pair, "tattu_1300_6s", frame), mission, bench_catalog())
    return EvaluationRequest(v, mission, backend=adapter.BACKEND, fidelity=adapter.FIDELITY,
                             inner_loop_settings={"min_lap_time_s": 8., "max_lap_time_s": 8.})


def test_profile_changes_path_and_gate_geometry_together():
    pytest.importorskip("mujoco")
    for environment in ("open_figure8_v1", "technical_figure8_v1", "restricted_figure8_v1"):
        req = request(environment)
        profile = track_profile(environment)
        sim = adapter.create_sim(req, 8.)
        assert sim.path.ax == profile.ax
        assert sim.ref.path is sim.path
        assert req.mission.path_length_m == pytest.approx(adapter.course_length_m(environment))
        for index, gate in enumerate(sim.track.gates):
            body = sim.model.body(f"gate{index}").id
            assert sim.data.xpos[body] == pytest.approx(gate.pos, abs=1e-5)
        assert min(g.inner for g in sim.track.gates) == pytest.approx(profile.minimum_opening_m)
    assert adapter.course_length_m("open_figure8_v1") > adapter.course_length_m("technical_figure8_v1")


def test_impossible_bottleneck_is_known_infeasibility_without_physics():
    req = request("restricted_figure8_v1", .2, "emax_2807_1300_hq743", "estimated_7in")
    evaluator = adapter.MujocoTaskEvaluator()
    result = evaluator.evaluate(req)
    assert result.status == "infeasible" and result.failure_code == "GATE_CLEARANCE"
    assert result.constraint_violations["static.gate_clearance_m"] > 0
    assert evaluator.physics_rollouts == 0


def test_payload_changes_mass_inertia_and_request_identity():
    from task2drone.provenance import identifier
    empty, loaded = request(), request(payload=.3)
    assert loaded.vehicle.total_mass_kg - empty.vehicle.total_mass_kg == pytest.approx(.3)
    assert loaded.vehicle.inertia_diagonal_kg_m2[0] > empty.vehicle.inertia_diagonal_kg_m2[0]
    assert identifier(empty) != identifier(loaded)
    with pytest.raises(ValueError, match="path_length"):
        adapter.validate_request(replace(empty, mission=replace(empty.mission, path_length_m=123)))
    legacy = replace(empty, backend="alan-mujoco-4.0.0-v2")
    with pytest.raises(ValueError, match="legacy|version"):
        adapter.validate_request(legacy)


@pytest.mark.parametrize("environment", ["open_figure8_v1", "technical_figure8_v1", "restricted_figure8_v1"])
def test_real_flight_completes_new_profile_and_replays(environment, tmp_path):
    pytest.importorskip("mujoco")
    from task2drone.evaluation import EvaluationService
    from task2drone.replay import save_winner, load_flight, create_replay_sim
    req = request(environment, payload=.2)
    # 8 seconds cuts the restricted corner outside the conservative aperture;
    # 12 seconds is a successful known fixture, not a claim every pace works.
    req = replace(req, inner_loop_settings={"min_lap_time_s": 12., "max_lap_time_s": 12.})
    service = EvaluationService(bench_catalog(), req.mission, adapter.MujocoTaskEvaluator(),
                                max_evaluations=1, backend=adapter.BACKEND, fidelity=adapter.FIDELITY,
                                inner_loop_settings=req.inner_loop_settings)
    trial = service.evaluate(req.vehicle.components)
    assert trial.feasible, trial.to_json()
    artifact = load_flight(save_winner(trial, tmp_path))
    sim = create_replay_sim(artifact)
    assert sim.path.ax == track_profile(environment).ax
    assert [i for _, i in artifact.outcome.gates_passed] == [0, 1, 2, 3, 4, 5, 0]
    assert math.isfinite(trial.results[0].metrics.energy_wh)
