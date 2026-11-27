"""Regressions for the supplemental fresh-contact racing audit."""

from dataclasses import replace
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from task2drone.adapters.mujoco import create_sim
from task2drone.race_collision_audit import FreshContacts, audit_flight, compare, load_cases

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.fixture(scope="module")
def cases():
    return load_cases(RESULTS)


def test_integrated_pose_detects_one_step_contact_without_changing_live_state(cases):
    mujoco = pytest.importorskip("mujoco")
    case = cases[0]
    config = case.configuration
    sim = create_sim(config.request, config.plan.reference_lap_time_s, plan=config.plan)
    sim.data.qpos[:3] = (0., -3., .0251)
    sim.data.qvel[2] = -1.
    sim.data.time = 2.
    mujoco.mj_forward(sim.model, sim.data)
    assert sim.data.ncon == 0
    fresh = FreshContacts(sim)
    size = mujoco.mj_stateSize(sim.model, mujoco.mjtState.mjSTATE_INTEGRATION)
    expected = np.empty(size)
    unwrapped = create_sim(config.request, config.plan.reference_lap_time_s, plan=config.plan)
    mujoco.mj_getState(sim.model, sim.data, expected, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_setState(unwrapped.model, unwrapped.data, expected, mujoco.mjtState.mjSTATE_INTEGRATION)

    fresh.step()
    unwrapped.step()
    actual = np.empty(size)
    mujoco.mj_getState(sim.model, sim.data, actual, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_getState(unwrapped.model, unwrapped.data, expected, mujoco.mjtState.mjSTATE_INTEGRATION)
    assert np.array_equal(actual, expected)
    assert sim.data.ncon == 0
    assert fresh.data.ncon > 0
    assert fresh.first_contact.time_s == pytest.approx(2.002)
    assert any(a == "world" or b == "world" for a, b in fresh.first_contact.body_pairs)


def test_archive_covers_all_positive_sources_and_deduplicates_flights(cases):
    from collections import Counter

    groups = Counter(origin.group for case in cases for origin in case.origins)
    assert groups == {"nominal_sweep": 16, "refinements": 4, "frozen_validation": 56,
                      "retiming_training": 86, "retiming_test": 91}
    assert len(cases) < sum(groups.values())
    assert len({c.configuration.audit_id for c in cases}) == len(cases)


def test_nominal_success_preserves_gate_sequence_and_metrics(cases):
    pytest.importorskip("mujoco")
    case = cases[0]
    replay = audit_flight(case.configuration)
    assert replay.result.success
    assert replay.first_contact is None
    reference = case.origins[0].outcome
    comparison = compare(reference, replay.result)
    assert comparison["same_gate_sequence"]
    assert abs(comparison["lap_time_delta_s"]) < 1e-8
    assert abs(comparison["lap_energy_delta_wh"]) < 1e-10
    changed = compare(reference, replace(replay.result, success=False, failure_code="COLLISION",
                                         lap_time_s=None, lap_energy_wh=None, gates_passed=[]))
    assert not changed["same_gate_sequence"]
    assert changed["lap_time_delta_s"] is None
