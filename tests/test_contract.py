import json
from dataclasses import FrozenInstanceError, replace

import pytest

from task2drone import CandidateDesign, EvaluationRequest, EvaluationResult, MissionSpec, TaskEvaluator
from task2drone.catalog import BuildError, build_vehicle, synthetic_catalog
from task2drone.demo import evaluate_example
from task2drone.mock import MockTaskEvaluator


@pytest.fixture
def mission():
    return MissionSpec("racing", "synthetic_course_v1")


@pytest.fixture
def evaluation_request(mission):
    candidate = CandidateDesign("pair_eco", "battery_4s", "frame_small")
    vehicle = build_vehicle(candidate, mission, synthetic_catalog())
    return EvaluationRequest(vehicle, mission, seed=42)


def test_valid_result_units_and_assembly(evaluation_request):
    result = MockTaskEvaluator().evaluate(evaluation_request)
    assert result.status == "ok"
    assert result.metrics.success
    # Independent accounting: FOUR motor/prop/ESC units + battery + frame +
    # fixed avionics + mission payload. Avionics are not silently massless/free.
    assert result.metrics.mass_kg == pytest.approx(4 * 0.075 + 0.30 + 0.19 + 0.12 + 0.05)
    assert result.metrics.cost_usd == 4 * 35 + 65 + 50 + 40
    assert evaluation_request.vehicle.total_max_thrust_n == 4 * 4
    assert evaluation_request.vehicle.avionics_power_w == 8
    assert result.metrics.time_s == pytest.approx(134.05604374661192)
    assert result.metrics.energy_wh == pytest.approx(5.530411641790969)
    assert all(g <= 0 for g in result.constraint_violations.values())
    assert result.failure_code is None
    assert result.failure_message is None
    assert result.provenance.seed == 42
    assert set(result.to_dict()["metrics"]) == {"mass_kg", "cost_usd", "time_s", "energy_wh", "success"}


def test_deterministic_result_and_provenance(evaluation_request):
    evaluator = MockTaskEvaluator()
    assert evaluator.evaluate(evaluation_request) == evaluator.evaluate(evaluation_request)
    other_seed = evaluator.evaluate(replace(evaluation_request, seed=43))
    original = evaluator.evaluate(evaluation_request)
    assert other_seed.metrics == original.metrics  # Mock intentionally has no randomness.
    assert other_seed.provenance.request_id != original.provenance.request_id
    assert other_seed.provenance.candidate_id == original.provenance.candidate_id


def test_integer_spelling_of_float_fields_survives_transport(evaluation_request):
    evaluation_request = replace(
        evaluation_request,
        mission=replace(evaluation_request.mission, path_length_m=1000),
        inner_loop_settings={"speed_scale": 1},
    )
    restored = EvaluationRequest.from_json(evaluation_request.to_json())
    evaluator = MockTaskEvaluator()
    assert evaluator.evaluate(evaluation_request) == evaluator.evaluate(restored)


@pytest.mark.parametrize("selection", [
    {"propulsion_pair_id": "pair_eco"},
    {"battery_id": "battery_6s"},
    {"frame_id": "frame_large"},
])
def test_each_design_choice_affects_properties_and_performance(mission, selection):
    base = CandidateDesign("pair_sport", "battery_4s", "frame_small")
    vehicles = [build_vehicle(c, mission, synthetic_catalog()) for c in (base, replace(base, **selection))]
    results = [MockTaskEvaluator().evaluate(EvaluationRequest(v, mission)) for v in vehicles]
    assert all(r.metrics.success for r in results)
    assert vehicles[0].total_mass_kg != vehicles[1].total_mass_kg
    assert vehicles[0].inertia_diagonal_kg_m2 != vehicles[1].inertia_diagonal_kg_m2
    assert results[0].metrics.time_s != results[1].metrics.time_s
    assert results[0].metrics.energy_wh != results[1].metrics.energy_wh


@pytest.mark.parametrize("changes, positive_key", [
    ({"max_cost_usd": 200.0}, "static.cost_usd"),
    ({"min_thrust_to_weight": 2.0}, "static.thrust_to_weight"),
    ({"max_mass_kg": 0.5}, "static.mass_kg"),
])
def test_infeasible_has_signed_violations(evaluation_request, changes, positive_key):
    result = MockTaskEvaluator().evaluate(replace(evaluation_request, mission=replace(evaluation_request.mission, **changes)))
    assert result.status == "infeasible"
    assert result.failure_code == "STATIC_CONSTRAINT_VIOLATION"
    assert positive_key in result.failure_message
    assert result.constraint_violations[positive_key] > 0
    assert not result.metrics.success
    assert result.metrics.time_s is None and result.metrics.energy_wh is None


@pytest.mark.parametrize("changes, positive_key", [
    ({"max_time_s": 1.0}, "mission.time_s"),
    ({"energy_reserve_fraction": 0.99}, "mission.energy_wh"),
])
def test_completed_evaluator_can_report_failed_mission(evaluation_request, changes, positive_key):
    result = MockTaskEvaluator().evaluate(replace(evaluation_request, mission=replace(evaluation_request.mission, **changes)))
    assert result.status == "ok"
    assert not result.metrics.success
    assert result.failure_code == "MISSION_CONSTRAINT_VIOLATION"
    assert result.constraint_violations[positive_key] > 0
    assert result.metrics.time_s is not None and result.metrics.energy_wh is not None


@pytest.mark.parametrize("name", ["propulsion_pair_id", "battery_id", "frame_id"])
def test_unknown_missing_and_blank_component_ids(evaluation_request, name):
    candidate = evaluation_request.vehicle.components
    with pytest.raises(BuildError, match=f"UNKNOWN_COMPONENT: unknown {name}"):
        build_vehicle(replace(candidate, **{name: "not_a_part"}), evaluation_request.mission, synthetic_catalog())
    with pytest.raises(ValueError, match="blank"):
        replace(candidate, **{name: " "})
    data = candidate.to_dict()
    del data[name]
    with pytest.raises(ValueError, match="malformed CandidateDesign"):
        CandidateDesign.from_dict(data)


def test_candidate_is_immutable(evaluation_request):
    with pytest.raises(FrozenInstanceError):
        evaluation_request.vehicle.components.frame_id = "frame_large"


def test_builder_rejects_voltage_and_clearance(mission):
    with pytest.raises(BuildError, match="INCOMPATIBLE_VOLTAGE"):
        build_vehicle(CandidateDesign("pair_eco", "battery_6s", "frame_small"), mission, synthetic_catalog())
    catalog = synthetic_catalog()
    catalog.frames["frame_small"] = replace(catalog.frames["frame_small"], arm_length_m=0.01)
    with pytest.raises(BuildError, match="PROPELLER_CLEARANCE"):
        build_vehicle(CandidateDesign("pair_eco", "battery_4s", "frame_small"), mission, catalog)


@pytest.mark.parametrize("category, component_id, changes", [
    ("propulsion_pairs", "pair_eco", {"unit_mass_kg": -1}),
    ("propulsion_pairs", "pair_eco", {"min_voltage_v": 50}),
    ("batteries", "battery_4s", {"energy_wh": float("inf")}),
    ("frames", "frame_small", {"mass_kg": -1}),
])
def test_nonphysical_catalog_values_rejected(category, component_id, changes):
    component = getattr(synthetic_catalog(), category)[component_id]
    with pytest.raises(ValueError):
        replace(component, **changes)


def test_public_json_round_trip(evaluation_request):
    result = MockTaskEvaluator().evaluate(evaluation_request)
    for model in (evaluation_request.vehicle.components, evaluation_request.mission, evaluation_request.vehicle, evaluation_request, result, result.provenance):
        assert type(model).from_json(model.to_json()) == model
    restored = EvaluationRequest.from_json(evaluation_request.to_json())
    assert isinstance(restored.vehicle.inertia_diagonal_kg_m2, tuple)
    assert MockTaskEvaluator().evaluate(restored) == result
    infeasible = MockTaskEvaluator().evaluate(replace(evaluation_request, mission=replace(evaluation_request.mission, max_cost_usd=1)))
    assert EvaluationResult.from_json(infeasible.to_json()) == infeasible


@pytest.mark.parametrize("field, value", [
    ("total_mass_kg", -1), ("total_max_thrust_n", 0), ("battery_energy_wh", float("inf")),
    ("nominal_voltage_v", float("nan")), ("inertia_diagonal_kg_m2", (1, 1, 10)),
    ("rotor_count", 6), ("avionics_power_w", -1), ("cost_breakdown_usd", {"battery": -1}),
])
def test_nonphysical_vehicle_values_rejected(evaluation_request, field, value):
    with pytest.raises(ValueError):
        replace(evaluation_request.vehicle, **{field: value})


@pytest.mark.parametrize("field, value", [
    ("payload_mass_kg", -1), ("path_length_m", 0), ("max_time_s", "fast"),
    ("min_thrust_to_weight", 0.9), ("energy_reserve_fraction", 1), ("max_cost_usd", True),
])
def test_invalid_mission_values_rejected(mission, field, value):
    with pytest.raises(ValueError):
        replace(mission, **{field: value})


def test_request_validation_and_version(evaluation_request):
    with pytest.raises(ValueError, match="rebuilt"):
        replace(evaluation_request, mission=replace(evaluation_request.mission, payload_mass_kg=0.2))
    with pytest.raises(ValueError, match="seed"):
        replace(evaluation_request, seed=-1)
    for version in ("2.0", None):
        data = json.loads(evaluation_request.to_json())
        if version is None:
            del data["schema_version"]
        else:
            data["schema_version"] = version
        with pytest.raises(ValueError, match="schema_version"):
            EvaluationRequest.from_dict(data)
    data = json.loads(evaluation_request.to_json())
    data["vehicle"]["surprise_field"] = 1
    with pytest.raises(ValueError, match="unknown ResolvedVehicle"):
        EvaluationRequest.from_dict(data)


@pytest.mark.parametrize("change", [
    {"status": "unknown"},
    {"status": "infeasible"},
    {"constraint_violations": {"mission.energy_wh": 1.0}},
    {"constraint_violations": {"mission.energy_wh": float("nan")}},
    {"failure_code": "FAKE_FAILURE"},
])
def test_malformed_results_rejected(evaluation_request, change):
    result = MockTaskEvaluator().evaluate(evaluation_request)
    with pytest.raises(ValueError):
        EvaluationResult.from_dict({**result.to_dict(), **change})


def test_result_failure_states_and_partial_metrics(evaluation_request):
    result = MockTaskEvaluator().evaluate(evaluation_request)
    partial = replace(result.metrics, success=False, time_s=None, energy_wh=None)
    with pytest.raises(ValueError, match="failure_code"):
        replace(result, metrics=partial, status="failed")
    with pytest.raises(ValueError, match="positive constraint"):
        replace(result, metrics=partial, status="infeasible", failure_code="BAD", failure_message="Bad")
    for status in ("timeout", "failed"):
        failure = replace(result, metrics=partial, status=status, failure_code="BACKEND_ERROR", failure_message="Example")
        assert EvaluationResult.from_json(failure.to_json()) == failure


def test_protocol_replacement_without_caller_changes(mission):
    class StandInAdapter:
        def evaluate(self, evaluation_request: EvaluationRequest) -> EvaluationResult:
            # Stand-in represents a backend that communicates through JSON.
            self.received = evaluation_request
            return EvaluationResult.from_json(MockTaskEvaluator().evaluate(evaluation_request).to_json())

    adapter = StandInAdapter()
    assert isinstance(MockTaskEvaluator(), TaskEvaluator)
    assert isinstance(adapter, TaskEvaluator)
    evaluation_request, result = evaluate_example(adapter, mission)
    assert adapter.received == evaluation_request
    assert result.metrics.success


def test_settings_and_environment_are_reproducible_inputs(evaluation_request):
    evaluator = MockTaskEvaluator()
    original = evaluator.evaluate(evaluation_request)
    slower = evaluator.evaluate(replace(evaluation_request, inner_loop_settings={"speed_scale": 0.9}))
    assert slower.metrics.time_s > original.metrics.time_s
    assert slower.provenance.request_id != original.provenance.request_id
    other_environment = evaluator.evaluate(replace(evaluation_request, mission=replace(evaluation_request.mission, environment_id="another")))
    assert other_environment.provenance.request_id != original.provenance.request_id
    for settings in ({"unknown": 1}, {"speed_scale": True}, {"speed_scale": 0}):
        with pytest.raises(ValueError):
            evaluator.evaluate(replace(evaluation_request, inner_loop_settings=settings))
    with pytest.raises(ValueError, match="mock supports only"):
        evaluator.evaluate(replace(evaluation_request, backend="real"))
