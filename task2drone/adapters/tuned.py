"""Joint controller/trajectory tuning with a fixed per-hardware rollout budget."""

import json
import math
from time import perf_counter

from task2drone.inner import FlightPlan, InnerSettings, PlanScore, optimize_plans
from task2drone.models import EvaluationRequest, EvaluationResult, Metrics
from task2drone.provenance import provenance
from task2drone.feasibility import static_violations
from task2drone.tracks import track_profile
from .mujoco import (FIDELITY, NATIVE_FAILURES, FlightOutcome, course_length_m, energy_model_id,
                     ensure_runtime, flight_screen, run_flight)

BACKEND = "alan-mujoco-4.0.0-joint-v1"


def validate_request(request: EvaluationRequest) -> InnerSettings:
    request.__post_init__()
    if request.backend != BACKEND or request.fidelity != FIDELITY:
        raise ValueError(f"joint tuning requires backend={BACKEND}, fidelity={FIDELITY}")
    if request.mission.task_id != "racing":
        raise ValueError("joint tuning supports racing missions")
    track_profile(request.mission.environment_id)
    if not math.isclose(request.mission.path_length_m, course_length_m(request.mission.environment_id), abs_tol=.01):
        raise ValueError("mission path_length_m must describe the nominal environment route")
    return InnerSettings.from_flat(request.inner_loop_settings)


def selected_plan(request, result):
    settings = validate_request(request)
    plan = FlightPlan.from_json(result.diagnostics["selected_plan"])
    if not settings.min_lap_time_s <= plan.reference_lap_time_s <= settings.max_lap_time_s:
        raise ValueError("selected plan pace outside requested bounds")
    trace = json.loads(result.diagnostics.get("inner_trials", "[]"))
    matches = [row for row in trace if row.get("plan") == plan.to_dict()]
    if len(matches) != 1 or matches[0].get("outcome") != json.loads(result.diagnostics["selected_flight"]):
        raise ValueError("selected plan/outcome is not the unique evaluated trace entry")
    return plan


class TunedTaskEvaluator:
    def __init__(self):
        self.physics_rollouts = 0

    def evaluate(self, request: EvaluationRequest) -> EvaluationResult:
        settings = validate_request(request)
        model_id = energy_model_id(request.vehicle)
        rejected = flight_screen(request)
        if rejected is not None:
            return rejected
        ensure_runtime()
        deadline = perf_counter() + settings.max_wall_time_s
        flights, trace = [], []

        def evaluate_plan(plan):
            telemetry = {}
            executed = perf_counter() < deadline
            if not executed:
                outcome = FlightOutcome(plan.reference_lap_time_s, False, None, None, 0., 0.,
                                        "ROLLOUT_TIMEOUT", "Joint tuning wall-time budget expired", [])
            else:
                self.physics_rollouts += 1
                outcome = run_flight(request, plan.reference_lap_time_s, plan=plan,
                                     telemetry=telemetry, deadline=deadline)
            flights.append(outcome)
            trace.append({"plan": plan.to_dict(), "outcome": outcome.to_dict(), "telemetry": telemetry,
                          "executed": executed})
            return PlanScore(outcome.success, outcome.lap_time_s, outcome.lap_energy_wh,
                             len(outcome.gates_passed), telemetry.get("tracking_rms_m", 0.),
                             known=outcome.failure_code != "ROLLOUT_TIMEOUT" and outcome.failure_code not in NATIVE_FAILURES)

        search = optimize_plans(evaluate_plan, settings)
        best = search.best
        chosen_index = search.trials.index(best) if best else max(range(len(flights)), key=lambda i: len(flights[i].gates_passed))
        chosen = flights[chosen_index]
        plan = search.trials[chosen_index].plan
        native_code = next((f.failure_code for f in flights if f.failure_code in NATIVE_FAILURES), None)
        numerical = native_code is not None
        timeout = not numerical and not search.completed
        success = best is not None and not numerical and not timeout
        violations = static_violations(request.vehicle, request.mission)
        violations.update({"mission.ordered_gates": float(max(0, 7-len(chosen.gates_passed))),
                           "mission.energy_wh": chosen.flight_energy_wh - request.vehicle.battery_energy_wh*(1-request.mission.energy_reserve_fraction),
                           "mission.time_s": (chosen.lap_time_s if chosen.lap_time_s is not None else chosen.sim_time_s)-request.mission.max_time_s,
                           "mission.safety": float(chosen.failure_code in ("COLLISION", "INVALID_STATE", "GATE_ORDER"))})
        return EvaluationResult(
            status="failed" if numerical else "timeout" if timeout else "ok",
            metrics=Metrics(request.vehicle.cost_usd, request.vehicle.total_mass_kg, success,
                            chosen.lap_time_s if chosen.lap_time_s is not None else chosen.sim_time_s,
                            chosen.lap_energy_wh if chosen.lap_energy_wh is not None else chosen.flight_energy_wh),
            provenance=provenance(request), constraint_violations=violations,
            failure_code=None if success else native_code if numerical else "ROLLOUT_TIMEOUT" if timeout else chosen.failure_code,
            failure_message=None if success else "Numerical failure during joint tuning" if numerical else
            "Joint tuning exceeded its wall-time budget" if timeout else chosen.failure_message,
            diagnostics={
                "energy_model": model_id,
                "simulator": "MuJoCo 4.0.0; bounded feedforward controller; gate-preserving spatial/timing optimization",
                "seed_policy": "Deterministic nominal physics; inner optimizer seed recorded separately",
                "selected_plan": plan.to_json(), "selected_flight": chosen.to_json(),
                "inner_trials": json.dumps(trace, sort_keys=True),
                "rollouts": json.dumps([f.to_dict() for f in flights], sort_keys=True),
                "incumbent_objective": json.dumps(search.incumbents),
                "inner_search_completed": json.dumps(search.completed),
                "physics_rollouts": json.dumps(sum(row["executed"] for row in trace)),
                "optimization_scope": "Bounded derivative-free local search, not a global continuous optimum",
            },
        )
