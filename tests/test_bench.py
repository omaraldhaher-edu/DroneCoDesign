"""Sourced static data and its explicitly approximate assembly model."""

from dataclasses import replace
import math

import pytest

from task2drone.bench import bench_catalog, bench_manifest, bench_power_w
from task2drone.catalog import build_vehicle
from task2drone.feasibility import screen
from task2drone.models import CandidateDesign, EvaluationRequest, MissionSpec


def vehicle(pair="emax_2207_1700_hq5543", battery="tattu_1050_6s", frame="estimated_5in"):
    return build_vehicle(CandidateDesign(pair, battery, frame),
                         MissionSpec("racing", "test", payload_mass_kg=0), bench_catalog())


def test_bench_values_are_exact_pairs_scaled_from_25v2_not_synthetic_peaks():
    catalog = bench_catalog()
    assert math.prod(len(getattr(catalog, key)) for key in
                     ("propulsion_pairs", "batteries", "frames")) == 27
    v = vehicle()
    ratio = 22.2 / 25.2
    assert v.total_max_thrust_n == pytest.approx(4 * 1.980 * 9.80665 * ratio**2)
    assert v.propulsion_max_power_w == pytest.approx(4 * 902.16 * ratio**3)
    assert v.battery_energy_wh == pytest.approx(23.31)
    assert v.battery_max_current_a == pytest.approx(136.5)
    assert v.total_mass_kg == pytest.approx(4 * (.0334 + .006 + .012) + .18 + .10 + .12)
    assert v.model_version == catalog.vehicle_model_version
    assert v.model_version.startswith("manufacturer-static-v1:")
    manifest = bench_manifest()
    assert manifest["retrieved_on"] == "2026-11-27"
    assert manifest["batteries"]["tattu_2200_6s"]["mass_kg"] == .346
    assert "assumptions" in manifest


def test_static_curve_interpolation_accounts_for_each_rotor_and_avionics():
    v = vehicle()
    r = 22.2 / 25.2
    t300, t500 = .300 * 9.80665 * r**2, .500 * 9.80665 * r**2
    assert bench_power_w(v, [0, 0, 0, 0]) == 8
    assert bench_power_w(v, [t300] * 4) == pytest.approx(8 + 4 * 65.52 * r**3)
    assert bench_power_w(v, [(t300 + t500) / 2] * 4) == pytest.approx(8 + 4 * (65.52 + 123.48) / 2 * r**3)
    assert bench_power_w(v, [v.total_max_thrust_n / 4] * 4) == pytest.approx(8 + v.propulsion_max_power_w)


def test_curve_identity_and_resolved_physics_cannot_silently_disagree():
    v = vehicle()
    for changed in (replace(v, model_version="manufacturer-static-v1:unknown"),
                    replace(v, total_max_thrust_n=v.total_max_thrust_n * .9),
                    replace(v, propulsion_max_power_w=v.propulsion_max_power_w * .9)):
        with pytest.raises(ValueError, match="bench|profile"):
            bench_power_w(changed, [1] * 4)
    with pytest.raises(ValueError, match="four|finite"):
        bench_power_w(v, [float("nan")] * 4)


def test_full_power_incompatible_battery_is_rejected_before_simulation():
    v = vehicle("emax_2807_1300_hq743", frame="estimated_7in")
    mission = MissionSpec("racing", "test", payload_mass_kg=0)
    rejected = screen(EvaluationRequest(v, mission))
    assert rejected and rejected.constraint_violations["static.supply_power_w"] > 0
    bigger = vehicle("emax_2807_1300_hq743", "tattu_1300_6s", "estimated_7in")
    assert screen(EvaluationRequest(bigger, mission)) is None


def test_adapter_rejects_relabelled_bench_and_unknown_models_before_physics():
    pytest.importorskip("numpy")
    from task2drone.adapters import mujoco as adapter
    for version in ("synthetic-fixture-v1", "typo", "manufacturer-static-v99:unknown"):
        v = replace(vehicle(), model_version=version)
        with pytest.raises(ValueError, match="bench|profile|model"):
            adapter.estimated_power_w(v, [1] * 4)
        req = EvaluationRequest(v, adapter.race_mission(), backend=adapter.BACKEND, fidelity=adapter.FIDELITY)
        evaluator = adapter.MujocoTaskEvaluator()
        with pytest.raises(ValueError, match="bench|profile|model"):
            evaluator.evaluate(req)
        with pytest.raises(ValueError, match="bench|profile|model"):
            adapter.create_sim(req, 8.)
        assert evaluator.physics_rollouts == 0
