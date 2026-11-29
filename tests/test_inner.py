import math

import pytest

from task2drone.inner import FlightPlan, InnerSettings, PlanScore, optimize_plans


def test_plan_and_search_inputs_validate_and_roundtrip():
    plan = FlightPlan(reference_lap_time_s=8, gate_slowdown=.4, corner_contraction=.08)
    assert FlightPlan.from_json(plan.to_json()) == plan
    assert InnerSettings.from_flat({"rollout_budget": 12., "optimizer_seed": 0.}).rollout_budget == 12
    with pytest.raises(ValueError):
        InnerSettings.from_flat({"rollout_budget": 12.5})
    for change in ({"kp": -1}, {"feedforward_scale": 2}, {"gate_slowdown": 1},
                   {"corner_contraction": .5}, {"kd": float("nan")}):
        with pytest.raises(ValueError):
            FlightPlan(**change)
    for change in ({"rollout_budget": 0}, {"optimizer_seed": -1},
                   {"optimizer_seed": 2**53}, {"optimizer_seed": 2**53+1},
                   {"min_lap_time_s": 17, "max_lap_time_s": 16}):
        with pytest.raises(ValueError):
            InnerSettings(**change)


def test_joint_search_respects_caps_bounds_determinism_and_improves_anchor():
    settings = InnerSettings(rollout_budget=32)
    def evaluate(plan):
        success = plan.reference_lap_time_s >= 6
        return PlanScore(success, plan.reference_lap_time_s + .01 * (plan.kp - 20)**2,
                         1., 7 if success else 2, abs(plan.kp - 20) / 20)
    first = optimize_plans(evaluate, settings)
    second = optimize_plans(evaluate, settings)
    assert first.to_json() == second.to_json()
    assert len(first.trials) == settings.rollout_budget
    assert len({trial.plan.to_json() for trial in first.trials}) == settings.rollout_budget
    assert first.best.score.success
    assert first.best.score.time_s < 7
    assert first.best.plan.feedforward_scale == 1
    assert all(settings.min_lap_time_s <= trial.plan.reference_lap_time_s <= settings.max_lap_time_s
               for trial in first.trials)
    assert all(a is None or b is not None and b <= a for a, b in
               zip(first.incumbents, first.incumbents[1:]))


def test_unknown_flight_stops_inner_search_without_inventing_infeasibility():
    run = optimize_plans(lambda plan: PlanScore(False, None, None, 0, 0, known=False),
                         InnerSettings(rollout_budget=12))
    assert len(run.trials) == 1 and not run.completed and run.best is None


def test_shaped_path_preserves_gate_positions_tangents_and_derivatives():
    np = pytest.importorskip("numpy")
    from sim.codesign_sim.track import Figure8
    from sim.codesign_sim.trajectory import GatePath, GateTimedReference
    base = Figure8(6, 3)
    path = GatePath(base, contraction=.08)
    for k in range(6):
        phi = (k + .5) * 2 * math.pi / 6
        assert path.p(phi) == pytest.approx(base.p(phi), abs=1e-12)
        assert path.dp(phi) == pytest.approx(base.dp(phi), abs=1e-12)
    for phi in (.2, .8, 1.7):
        h = 1e-5
        assert path.dp(phi) == pytest.approx((path.p(phi+h)-path.p(phi-h))/(2*h), abs=1e-7)
        assert path.ddp(phi) == pytest.approx((path.dp(phi+h)-path.dp(phi-h))/(2*h), abs=1e-6)
    ref = GateTimedReference(path, (0, -3, .1), lap_time=8, slowdown=.5)
    for t in (3.2, 6.7, 9.1):
        h = 1e-5
        pos, vel, acc = ref(t)
        assert vel == pytest.approx((ref(t+h)[0]-ref(t-h)[0])/(2*h), abs=1e-6)
        assert acc == pytest.approx((ref(t+h)[1]-ref(t-h)[1])/(2*h), abs=1e-5)
    phases = [ref.phase(t)[0] for t in np.linspace(2, 15, 1000)]
    assert all(a <= b for a,b in zip(phases, phases[1:]))


def test_tracking_feedforward_tracks_rotating_heading_and_stays_bounded():
    np = pytest.importorskip("numpy")
    mujoco = pytest.importorskip("mujoco")
    from sim.codesign_sim.drone_model import DroneDesign, build_mjcf
    from sim.codesign_sim.tracking_controller import TrackingController
    design = DroneDesign()
    model = mujoco.MjModel.from_xml_string(build_mjcf(design))
    ctrl = TrackingController(model, design, feedforward_scale=1)
    p = np.array([0., 0., 2.])
    ctrl.position_controller(p, np.array([1.,0,0]), np.eye(3), (p, np.array([1.,0,0]), np.zeros(3)))
    angle = 2 * model.opt.timestep
    rotation = np.array([[math.cos(angle), -math.sin(angle), 0], [math.sin(angle), math.cos(angle), 0], [0,0,1]])
    velocity = rotation[:,0]
    _, rates = ctrl.position_controller(p, velocity, rotation, (p, velocity, np.zeros(3)))
    assert rates[2] == pytest.approx(2., abs=.001)
    _, rates = ctrl.position_controller(p, -velocity, rotation, (p, -velocity, np.zeros(3)))
    assert np.isfinite(rates).all() and np.linalg.norm(rates) <= 12.000001


def test_optional_heading_slew_does_not_snap_at_speed_threshold_or_wrap():
    np=pytest.importorskip("numpy");mujoco=pytest.importorskip("mujoco")
    from sim.codesign_sim.drone_model import DroneDesign,build_mjcf
    from sim.codesign_sim.tracking_controller import TrackingController
    design=DroneDesign();model=mujoco.MjModel.from_xml_string(build_mjcf(design))
    ctrl=TrackingController(model,design,yaw_rate_limit=1.)
    point=np.array([0.,0.,2.]);previous=0.
    for velocity in ([.49,0,0],[0,.51,0],[-.6,0,0],[0,-.6,0]):
        velocity=np.array(velocity)
        ctrl.position_controller(point,velocity,np.eye(3),(point,velocity,np.zeros(3)))
        difference=math.atan2(math.sin(ctrl._last_yaw-previous),math.cos(ctrl._last_yaw-previous))
        assert abs(difference)<=model.opt.timestep+1e-12
        previous=ctrl._last_yaw
    ctrl._last_yaw=math.pi-.0005
    velocity=np.array([-1.,-.001,0.])
    ctrl.position_controller(point,velocity,np.eye(3),(point,velocity,np.zeros(3)))
    assert ctrl._last_yaw>math.pi-.0005  # Follow the short turn across +/-pi.
