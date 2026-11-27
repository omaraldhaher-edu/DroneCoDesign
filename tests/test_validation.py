"""Frozen-plan verification against the real MuJoCo plant and archived race results."""

from dataclasses import replace
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from task2drone.adapters.mujoco import create_sim
from task2drone.validation import (
    Scenario, apply_scenario, evaluate_frozen, load_plans, make_scenarios, physics_checks,
    summarize,
)

SOURCE = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture(scope="module")
def plans():
    return load_plans(SOURCE)


@pytest.fixture
def frozen(plans):
    return plans[0]


def test_common_scenarios_are_roundtrippable_reproducible_bounded_draws():
    scenarios = make_scenarios(20261127, 20)
    assert scenarios == make_scenarios(20261127, 20)
    assert scenarios != make_scenarios(20261128, 20)
    assert len({scenario.scenario_id for scenario in scenarios}) == len(scenarios)
    assert scenarios[0] == Scenario("nominal", "nominal")
    draws = [scenario for scenario in scenarios if scenario.kind == "iid"]
    assert len(draws) == 20
    assert len(set(s.mass_scale for s in draws)) == 20
    for scenario in draws:
        assert scenario == Scenario.from_json(scenario.to_json())
        assert .95 <= scenario.mass_scale <= 1.05
        assert .9 <= scenario.thrust_scale <= 1.05
        assert .8 <= scenario.motor_lag_scale <= 1.25
        assert .7 <= scenario.drag_scale <= 1.3
        assert max(map(abs, scenario.wind_xy_m_s)) <= 2
        assert scenario.timestep_s == .002


@pytest.mark.parametrize("change", [
    {"mass_scale": 0},
    {"thrust_scale": float("nan")},
    {"drag_scale": -1},
    {"timestep_s": .05},
    {"schema_version": "9.0"},
])
def test_invalid_scenarios_are_rejected(change):
    with pytest.raises(ValueError):
        Scenario("bad", "stress", **change)


def test_source_selects_same_capability_plans_and_separates_refinement(plans):
    assert len(plans) == 6
    assert [(p.case_id, p.role, p.request.inner_loop_settings["rollout_budget"]) for p in plans] == [
        ("0.3 kg / 0.50 m", "Co-design", 32),
        ("0.3 kg / 0.50 m", "Fixed hardware", 32),
        ("0.6 kg / 0.70 m", "Co-design", 32),
        ("0.6 kg / 0.70 m", "Fixed hardware", 32),
        ("0.8 kg / 0.35 m", "Both (32 proposals)", 32),
        ("0.8 kg / 0.35 m", "Same hardware (96 proposals)", 96),
    ]
    assert plans[-2].request.vehicle == plans[-1].request.vehicle
    assert plans[-1].nominal_lap_time_s == pytest.approx(7.6511039164)
    assert plans[2].request.vehicle.components.propulsion_pair_id == "emax_2807_1300_hq743"
    assert plans[0].plan.reference_lap_time_s != plans[1].plan.reference_lap_time_s


def test_scenario_updates_active_plant_without_resetting_frozen_controller(frozen):
    mujoco = pytest.importorskip("mujoco")
    req, plan = frozen.request, frozen.plan
    sim = create_sim(req, plan.reference_lap_time_s, plan=plan)
    sim.step(12)
    start_time = sim.t
    state_size = mujoco.mj_stateSize(sim.model, mujoco.mjtState.mjSTATE_PHYSICS)
    before = np.empty(state_size)
    after = np.empty_like(before)
    mujoco.mj_getState(sim.model, sim.data, before, mujoco.mjtState.mjSTATE_PHYSICS)
    params = sim.model.actuator_dynprm[:, 0].copy()
    gear = sim.model.actuator_gear.copy()
    gravity = sim.model.opt.gravity.copy()
    bid = sim.model.body("quad").id
    apply_scenario(sim, Scenario("perturbed", "stress", mass_scale=1.05,
                                 thrust_scale=.9, motor_lag_scale=1.25, drag_scale=1.3,
                                 wind_xy_m_s=(2., -1.), timestep_s=.001))
    mujoco.mj_getState(sim.model, sim.data, after, mujoco.mjtState.mjSTATE_PHYSICS)
    assert after == pytest.approx(before)
    assert sim.t == start_time
    assert sim.model.body_subtreemass[bid] == pytest.approx(1.05 * req.vehicle.total_mass_kg)
    assert sim.model.body_inertia[bid] == pytest.approx(np.array(req.vehicle.inertia_diagonal_kg_m2) * 1.05)
    assert sim.ctrl.mass == pytest.approx(req.vehicle.total_mass_kg)
    assert sim.ctrl.J == pytest.approx(np.diag(req.vehicle.inertia_diagonal_kg_m2))
    assert sim.ctrl.kp == plan.kp
    assert sim.model.actuator_dynprm[:, 0] == pytest.approx(1.25 * params)
    assert sim.model.actuator_gear == pytest.approx(.9 * gear)
    assert sim.model.opt.wind == pytest.approx((2, -1, 0))
    assert sim.model.opt.density == pytest.approx(1.225 * 1.3)
    assert sim.model.opt.gravity == pytest.approx(gravity)
    assert sim.ctrl._dt == sim.model.opt.timestep == .001


def test_nominal_frozen_flight_reproduces_sweep_and_timestep_run_uses_same_plan(frozen):
    pytest.importorskip("mujoco")
    nominal = evaluate_frozen(frozen, Scenario("nominal", "nominal"))
    assert nominal.status == "success"
    assert nominal.outcome.lap_time_s == pytest.approx(frozen.nominal_lap_time_s, abs=1e-8, rel=0)
    assert nominal.outcome.lap_energy_wh == pytest.approx(frozen.nominal_lap_energy_wh, abs=1e-10, rel=0)
    fine = evaluate_frozen(frozen, Scenario("half", "stress", timestep_s=.001))
    assert fine.outcome.reference_lap_time_s == frozen.plan.reference_lap_time_s
    assert fine.outcome.to_dict() != nominal.outcome.to_dict()
    assert fine.status in ("success", "mission_failure")


def test_plant_checks_verify_hover_thrust_lag_drag_and_energy(frozen):
    pytest.importorskip("mujoco")
    checks = physics_checks(frozen)
    assert checks["hover_vertical_accel_m_s2"] == pytest.approx(0, abs=1e-10)
    assert checks["derated_hover_vertical_accel_m_s2"] == pytest.approx(-.981, abs=1e-10)
    assert checks["lag_command_step_ratio"] == pytest.approx(.8)
    assert checks["wind_passive_force_x_n"] > 0
    assert checks["power_at_zero_thrust_w"] == pytest.approx(frozen.request.vehicle.avionics_power_w)
    assert abs(checks["energy_step_error_wh"]) < 1e-12
    assert checks["energy_reserve_termination"] == "ENERGY_LIMIT"


def test_native_initialization_error_leaves_unknown(frozen, monkeypatch):
    mujoco = pytest.importorskip("mujoco")
    from task2drone import validation

    def fail(*args, **kwargs):
        raise mujoco.FatalError("Native initialization failed")

    monkeypatch.setattr(validation, "create_sim", fail)
    attempt = evaluate_frozen(frozen, Scenario("nominal", "nominal"))
    assert attempt.status == "unknown"
    assert attempt.outcome.failure_code == "SIMULATOR_ERROR"


def test_robustness_summary_keeps_stress_and_unknown_out_of_interval(frozen):
    pytest.importorskip("mujoco")
    nominal = evaluate_frozen(frozen, Scenario("nominal", "nominal"))
    scenarios = [
        Scenario("nominal", "nominal"),
        Scenario("iid-01", "iid"), Scenario("iid-02", "iid"),
        Scenario("stress", "stress"),
    ]
    success, unknown, stress = [
        replace(nominal, scenario_id=scenario.scenario_id) for scenario in scenarios[1:]
    ]
    unknown = replace(unknown, outcome=replace(unknown.outcome,
                                              success=False, failure_code="INVALID_STATE"))
    report = summarize([frozen], scenarios, [nominal, success, unknown, stress])
    iid = report["plans"][0]["iid"]
    assert iid["trials"] == 2 and iid["successes"] == 1 and iid["unknown"] == 1
    assert iid["wilson_95"] is None
    assert iid["observed_success_fraction_bounds"] == [0.5, 1.0]
    assert report["plans"][0]["stress"]["stress"] == "success"


def test_retiming_splits_draws_and_changes_only_the_reference_duration(frozen):
    from task2drone.validation import retime_scenarios, retime_variants

    training, test = retime_scenarios()
    assert len(training) == 8 and len(test) == 21
    assert training[0].scenario_id == "train-1001"
    assert test[0] == Scenario("nominal", "nominal")
    assert test[-1].scenario_id == "test-2020"
    assert len({s.mass_scale for s in [*training, *test]}) == 29
    variants = retime_variants(frozen)
    assert [v.multiplier for v in variants] == [1., 1.2, 1.5, 2.]
    for variant in variants:
        assert variant.source_plan_id == frozen.plan_id
        target = min(25., frozen.plan.reference_lap_time_s * variant.multiplier)
        assert variant.plan == replace(frozen.plan, reference_lap_time_s=target)


def test_retiming_ranks_completion_before_pace_and_preserves_unknown(frozen):
    from task2drone.adapters.mujoco import FlightOutcome
    from task2drone.validation import Attempt, choose_retiming, retime_variants

    variants = retime_variants(frozen)
    counts = [4, 8, 8, 7]
    times = [4., 9., 7., 5.]
    successes = [FlightOutcome(v.plan.reference_lap_time_s, True, t, 1., 1.2, 10., None, None, [])
                 for v, t in zip(variants, times, strict=True)]
    rows = {
        variant.variant_id: [
            Attempt(variant.variant_id, f"train-{index}", outcome if index < count else replace(
                outcome, success=False, failure_code="COLLISION"))
            for index in range(8)
        ]
        for variant, outcome, count in zip(variants, successes, counts, strict=True)
    }
    chosen, state = choose_retiming(variants, rows)
    assert chosen == variants[2] and state == "selected"

    first = rows[variants[0].variant_id][0]
    rows[variants[0].variant_id][0] = replace(first, outcome=replace(first.outcome, success=False,
                                                                    failure_code="SIMULATOR_ERROR"))
    assert choose_retiming(variants, rows) == (None, "unknown")
    failed = {key: [replace(row, outcome=replace(row.outcome, success=False,
                                               failure_code="COLLISION")) for row in attempts]
              for key, attempts in rows.items()}
    assert choose_retiming(variants, failed) == (None, "no_training_success")
