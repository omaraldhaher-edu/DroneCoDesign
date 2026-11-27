import json
from dataclasses import replace

import pytest

pytest.importorskip("numpy")
from task2drone.adapters import tuned
from task2drone.adapters import mujoco as legacy
from task2drone.bench import bench_catalog
from task2drone.catalog import build_vehicle
from task2drone.evaluation import EvaluationService, validate_response
from task2drone.inner import InnerSettings, FlightPlan
from task2drone.models import CandidateDesign, EvaluationRequest
from task2drone.tracks import gap_environment_id


def request(gap=.43):
    mission = legacy.race_mission(environment_id=gap_environment_id(gap), payload_mass_kg=.3)
    v = build_vehicle(CandidateDesign("emax_2207_1700_hq5543", "tattu_2200_6s", "estimated_5in"),
                      mission, bench_catalog())
    return EvaluationRequest(v, mission, backend=tuned.BACKEND, fidelity=tuned.FIDELITY,
                             inner_loop_settings=InnerSettings(rollout_budget=12).to_dict())


def test_tuned_controller_and_path_have_versioned_identity_and_static_screen():
    req = request(.3)
    evaluator = tuned.TunedTaskEvaluator()
    result = evaluator.evaluate(req)
    assert result.status == "infeasible" and evaluator.physics_rollouts == 0
    assert result.failure_code == "GATE_CLEARANCE"
    with pytest.raises(ValueError, match="unknown|fields"):
        evaluator.evaluate(replace(req, inner_loop_settings={"bad": 1}))


def test_real_joint_tuning_has_exact_cap_and_selected_plan_reproduces(tmp_path):
    pytest.importorskip("mujoco")
    from task2drone.replay import save_winner, load_flight, create_replay_sim
    req = request()
    evaluator = tuned.TunedTaskEvaluator()
    service = EvaluationService(bench_catalog(), req.mission, evaluator, max_evaluations=1,
                                backend=tuned.BACKEND, fidelity=tuned.FIDELITY,
                                inner_loop_settings=req.inner_loop_settings)
    trial = service.evaluate(req.vehicle.components)
    assert trial.feasible, trial.to_json()
    result = trial.results[0]
    validate_response(trial.requests[0], result)
    trace = json.loads(result.diagnostics["inner_trials"])
    assert len(trace) == 12 and evaluator.physics_rollouts == 12
    assert all("plan" in row and "telemetry" in row for row in trace)
    assert result.metrics.time_s <= min(row["outcome"]["lap_time_s"] for row in trace
                                       if row["outcome"]["success"])
    selected = FlightPlan.from_json(result.diagnostics["selected_plan"])
    artifact = load_flight(save_winner(trial, tmp_path))
    sim = create_replay_sim(artifact)
    assert sim.ctrl.kp == selected.kp
    assert sim.ref.w == pytest.approx(2*3.141592653589793/selected.reference_lap_time_s)
    assert artifact.outcome.lap_time_s == result.metrics.time_s


def test_numerical_failure_leaves_tuning_outcome_unknown(monkeypatch):
    pytest.importorskip("mujoco")
    def broken(req, pace, **kwargs):
        return legacy.FlightOutcome(pace, False, None, None, 0., 0., "INVALID_STATE", "Test failure", [])
    monkeypatch.setattr(tuned, "run_flight", broken)
    evaluator = tuned.TunedTaskEvaluator()
    result = evaluator.evaluate(request())
    assert result.status == "failed" and not result.metrics.success
    assert evaluator.physics_rollouts == 1


def test_joint_sweep_uses_identical_baseline_request_and_archives_settings(tmp_path):
    from task2drone.payload_gap import run_sweep, FIXED_HARDWARE
    from task2drone.models import EvaluationResult, Metrics
    from task2drone.provenance import provenance
    from task2drone.search import OptimizationRun
    class Fast:
        physics_rollouts = 0
        def evaluate(self, request):
            v = request.vehicle
            return EvaluationResult(status="ok", metrics=Metrics(v.cost_usd,v.total_mass_kg,True,8.,.1),
                                    provenance=provenance(request), constraint_violations={})
    report = run_sweep(tmp_path / "joint", payloads_kg=(0.,), gaps_m=(.7,),
                       settings=InnerSettings(rollout_budget=12), evaluator_factory=Fast)
    assert report["backend"] == tuned.BACKEND and report["inner_mode"] == "joint"
    cell = report["cells"][0]
    run = OptimizationRun.from_json(__import__("pathlib").Path(cell["run_path"]).read_text())
    baseline = next(trial for trial in run.trials if trial.candidate == FIXED_HARDWARE)
    assert cell["fixed_hardware"]["candidate"] == FIXED_HARDWARE.to_dict()
    assert baseline.requests[0].inner_loop_settings["rollout_budget"] == 12
    assert run.backend_evaluations == report["backend_evaluations"]


def test_replay_cannot_substitute_an_unevaluated_controller():
    from task2drone.models import EvaluationResult, Metrics
    from task2drone.provenance import provenance
    req = request()
    plan = FlightPlan.legacy(12.)
    outcome = legacy.FlightOutcome(12.,True,12.,1.,1.2,16.,None,None,
                                   [(float(i+1),i%6) for i in range(7)])
    result = EvaluationResult(status="ok", metrics=Metrics(req.vehicle.cost_usd,req.vehicle.total_mass_kg,True,12.,1.),
                              provenance=provenance(req), constraint_violations={},
                              diagnostics={"selected_plan":plan.to_json(), "selected_flight":outcome.to_json(),
                                           "inner_trials":json.dumps([{"plan":plan.to_dict(),"outcome":outcome.to_dict()}])})
    assert tuned.selected_plan(req,result) == plan
    tampered = replace(result,diagnostics={**result.diagnostics,"selected_plan":replace(plan,kp=99).to_json()})
    with pytest.raises(ValueError, match="evaluated|plan|trace"):
        tuned.selected_plan(req,tampered)


def test_native_solver_exception_is_unknown_and_debited(monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    req = request()
    sim = legacy.create_sim(req,16.)
    def fatal_step():
        raise mujoco.FatalError("Test native solver error")
    monkeypatch.setattr(sim,"step",fatal_step)
    monkeypatch.setattr(legacy,"create_sim",lambda *args,**kwargs: sim)
    evaluator = tuned.TunedTaskEvaluator()
    result = evaluator.evaluate(req)
    assert result.status == "failed" and result.failure_code == "SIMULATOR_ERROR"
    assert not result.metrics.success and evaluator.physics_rollouts == 1
    assert len(json.loads(result.diagnostics["inner_trials"])) == 1
