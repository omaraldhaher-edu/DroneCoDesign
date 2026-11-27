"""Delivery acceptance and attachment regressions against native MuJoCo."""

from dataclasses import replace
import math
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from task2drone.bench import bench_catalog
from task2drone.catalog import build_vehicle
from task2drone.evaluation import validate_response
from task2drone.inner import FlightPlan
from task2drone.models import CandidateDesign, EvaluationRequest


def _request(**settings):
    from task2drone.delivery import DeliverySettings, build_delivery_request, delivery_mission

    mission = delivery_mission(payload_mass_kg=.3, gap_width_m=.43)
    candidate = CandidateDesign("emax_2207_1700_hq5543", "tattu_2200_6s", "estimated_5in")
    # The tuned-v1 winner at 300 g / 0.43 m, with a common 1.2x slower pace.
    plan = FlightPlan(5.3675 * 1.2, kp=22.2784, kd=7.99568, gate_slowdown=.417)
    return build_delivery_request(candidate, mission, bench_catalog(), DeliverySettings(plan, **settings))


def test_centered_payload_cube_moments_match_uniform_density():
    from task2drone.delivery import delivery_mission

    req = _request()
    dry = build_vehicle(req.vehicle.components, replace(delivery_mission(), payload_mass_kg=0),
                        bench_catalog())
    assert req.vehicle.total_mass_kg == pytest.approx(dry.total_mass_kg + .3)
    # 300 g at 300 kg/m^3 is a 0.10 m cube, with I=1/6*m*side^2.
    assert np.asarray(req.vehicle.inertia_diagonal_kg_m2) - dry.inertia_diagonal_kg_m2 == pytest.approx(
        (.0005, .0005, .0005))
    assert EvaluationRequest.from_json(req.to_json()).to_dict() == req.to_dict()


def test_payload_switch_preserves_integration_state_and_changes_collision_and_controller():
    mujoco = pytest.importorskip("mujoco")
    from task2drone.delivery import DeliveryFlight

    req = _request()
    flight = DeliveryFlight(req)
    model, data = flight.sim.model, flight.sim.data
    body = model.body("quad").id
    payload = model.geom("carried_payload").id

    # The cube extends below the core at this test pose.
    data.qpos[:3] = (0, -3, .04)
    data.qvel[:] = np.linspace(.01, .06, 6)
    data.act[:] = np.linspace(1., 4., 4)
    data.ctrl[:] = np.linspace(3., 6., 4)
    data.time = 13.2
    data.qacc_warmstart[:] = np.linspace(.1, .6, 6)
    mujoco.mj_forward(model, data)

    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    before = np.empty(mujoco.mj_stateSize(model, spec))
    after = np.empty_like(before)
    mujoco.mj_getState(model, data, before, spec)
    assert payload not in {g for contact in data.contact[:data.ncon] for g in contact.geom}
    dry_mass = model.body_mass[body]
    dry_inertia = model.body_inertia[body].copy()
    yaw_before = .34
    flight.sim.ctrl._last_yaw = yaw_before

    flight.set_payload(True)
    mujoco.mj_getState(model, data, after, spec)
    assert np.array_equal(before, after)
    assert payload in {g for contact in data.contact[:data.ncon] for g in contact.geom}
    assert model.body_mass[body] == pytest.approx(dry_mass + .3)
    assert model.body_subtreemass[body] == pytest.approx(dry_mass + .3)
    assert model.body_inertia[body] == pytest.approx(dry_inertia + .0005)
    assert flight.sim.ctrl.mass == pytest.approx(model.body_mass[body])
    assert np.diag(flight.sim.ctrl.J) == pytest.approx(model.body_inertia[body])
    assert flight.sim.ctrl._last_yaw == yaw_before

    flight.set_payload(False)
    mujoco.mj_getState(model, data, after, spec)
    assert np.array_equal(before, after)
    assert payload not in {g for contact in data.contact[:data.ncon] for g in contact.geom}
    assert model.body_mass[body] == pytest.approx(dry_mass)
    assert model.body_inertia[body] == pytest.approx(dry_inertia)
    assert flight.sim.ctrl.mass == pytest.approx(dry_mass)


def test_full_flight_orders_loaded_gates_and_checks_three_continuous_dwells(tmp_path):
    pytest.importorskip("mujoco")
    from task2drone.delivery import DeliveryArtifact, DeliveryTaskEvaluator, parse_settings, replay_delivery

    req = _request()
    evaluator = DeliveryTaskEvaluator()
    result = evaluator.evaluate(req)
    validate_response(req, result)
    assert result.metrics.success, result.to_json()
    assert evaluator.physics_rollouts == 1
    assert result.metrics.time_s < req.mission.max_time_s
    assert result.metrics.energy_wh <= req.vehicle.battery_energy_wh * (1 - req.mission.energy_reserve_fraction)

    artifact = replay_delivery(req, result)
    path = tmp_path / "replay.json"
    path.write_text(artifact.to_json())
    saved = DeliveryArtifact.from_json(path.read_text())
    saved.validate()
    events = saved.outcome.events
    assert [e.name for e in events] == [
        "takeoff", "pickup_dwell_started", "payload_attached",
        "gate_0", "gate_1", "gate_2", "gate_3", "gate_4", "gate_5",
        "delivery_dwell_started", "payload_detached", "home_dwell_started", "mission_complete",
    ]
    assert all(events[i].time_s < events[i+1].time_s for i in range(len(events)-1))
    assert all(event.loaded for event in events[2:10])
    assert all(not event.loaded for event in [*events[:2], *events[10:]])
    settings = parse_settings(req)
    for first, last, goal in ((1, 2, (0, -2.5, 2.)), (9, 10, (0, 0, 3.3)), (11, 12, (0, -3, 1.))):
        assert events[last].time_s - events[first].time_s >= settings.dwell_s - 1e-8
        samples = [s for s in saved.outcome.trajectory
                   if events[first].time_s <= s.time_s <= events[last].time_s]
        assert samples
        for sample in samples:
            assert np.linalg.norm(np.asarray(sample.position_m) - goal) <= settings.position_tolerance_m
            assert np.linalg.norm(sample.velocity_m_s) < settings.speed_tolerance_m_s
    assert saved.outcome.trajectory[0].energy_wh == 0.
    assert saved.outcome.trajectory[-1].energy_wh == result.metrics.energy_wh
    assert saved.outcome.trajectory[-1].time_s == result.metrics.time_s
    assert all(a.energy_wh <= b.energy_wh for a, b in zip(saved.outcome.trajectory, saved.outcome.trajectory[1:]))
    assert not saved.outcome.trajectory[-1].loaded

    changed = replace(saved, outcome=replace(saved.outcome, energy_wh=.01))
    with pytest.raises(ValueError, match="outcome"):
        changed.validate()

    just_short = replace(req.mission, max_time_s=math.nextafter(result.metrics.time_s, -math.inf))
    late = evaluator.evaluate(replace(req, mission=just_short))
    assert late.failure_code == "MISSION_TIME_LIMIT"
    assert late.metrics.time_s <= just_short.max_time_s


def test_static_gate_screen_includes_payload_shape_and_timeout_energy_stop_the_mission():
    pytest.importorskip("mujoco")
    from task2drone.delivery import DeliveryTaskEvaluator

    evaluator = DeliveryTaskEvaluator()
    oversized = evaluator.evaluate(_request(payload_density_kg_m3=1.))
    assert oversized.failure_code == "GATE_CLEARANCE"
    assert oversized.status == "infeasible" and evaluator.physics_rollouts == 0
    assert oversized.constraint_violations["static.loaded_gate_clearance_m"] > 0.

    req = _request()
    late = evaluator.evaluate(replace(req, mission=replace(req.mission, max_time_s=3.)))
    assert late.failure_code == "MISSION_TIME_LIMIT"
    assert late.metrics.time_s <= 3. + 1e-9 and late.metrics.energy_wh > 0.
    drained = evaluator.evaluate(replace(req, mission=replace(req.mission, energy_reserve_fraction=.99999)))
    assert drained.failure_code == "ENERGY_LIMIT"
    assert drained.metrics.energy_wh > req.vehicle.battery_energy_wh * .00001
    assert evaluator.physics_rollouts == 2


def test_study_source_loads_every_catalog_choice_including_screened_hardware():
    from task2drone.delivery_study import load_racing_trials
    from task2drone.payload_gap import FIXED_HARDWARE

    source = Path(__file__).resolve().parents[1] / "results/joint_tuning_v1/trials.jsonl.gz"
    cells = load_racing_trials(source, .3, (.43, .5))
    for trials in cells.values():
        assert len(trials) == 27
        fixed = trials[FIXED_HARDWARE]
        assert fixed.plan is not None and len(fixed.request_id) == 64
        assert fixed.physics_rollouts == 32
    assert sum(t.plan is not None for t in cells[.43].values()) == 12
    assert sum(t.plan is not None for t in cells[.5].values()) == 20


def test_fast_sample_restarts_pickup_dwell():
    pytest.importorskip("mujoco")
    from task2drone.delivery import DeliveryFlight, PICKUP

    flight = DeliveryFlight(_request())
    state = flight.sim.data
    state.qpos[:3] = PICKUP
    for time_s, speed_m_s in ((3., 0.), (4., .21), (4.5, 0.), (5.2, 0.)):
        state.time = time_s
        state.qvel[0] = speed_m_s
        flight._advance_phase()
        assert not flight.loaded

    state.time = 6.5
    flight._advance_phase()
    assert flight.loaded and flight.phase == "ingress"
    assert flight.events[-2].time_s == 4.5
    assert flight.events[-1].time_s == 6.5


def test_carry_brakes_continuously_to_a_stop_beyond_the_last_gate():
    from sim.codesign_sim.trajectory import GatePath
    from task2drone.delivery import CarryReference
    from task2drone.tracks import track_profile

    base, _ = track_profile("technical_gap_v1:0.43").build()
    plan = FlightPlan(5.5, gate_slowdown=.417, corner_contraction=.1)
    route = CarryReference(GatePath(base, plan.corner_contraction), plan)
    phases = np.array([route.phase(t)[0] for t in np.linspace(0., route.finish_s, 400)])
    assert np.all(np.diff(phases) > 0.)
    assert phases[-1] > 11 * np.pi / 6  # Nominal phase of the last gate.
    assert route(route.finish_s)[0] == pytest.approx((0., 0., 3.3))
    assert route(route.finish_s)[1:] == pytest.approx(np.zeros((2, 3)))
    for time_s in (route.brake_start_s, route.finish_s):
        before = np.asarray(route(time_s - 1e-7))
        after = np.asarray(route(time_s + 1e-7))
        assert before == pytest.approx(after, abs=1e-4)


def test_contact_is_scored_at_the_integrated_pose_even_on_the_last_tick():
    mujoco = pytest.importorskip("mujoco")
    from task2drone.delivery import DeliveryFlight

    request = _request()
    flight = DeliveryFlight(replace(request, mission=replace(request.mission, max_time_s=.002)))
    flight.set_payload(True)
    data = flight.sim.data
    data.qpos[:3] = (0, -3, .0501)  # The 100 mm cube starts 0.1 mm above the floor.
    data.qvel[:3] = (0, 0, -1.)
    mujoco.mj_forward(flight.sim.model, data)
    assert data.ncon == 0

    outcome = flight.run()
    assert outcome.time_s == pytest.approx(.002)
    assert outcome.failure_code == "COLLISION"
    assert "payload" in outcome.failure_message
