"""MuJoCo gate-racing adapter. Flight dynamics are simulated; power is estimated.

Import MuJoCo only when constructing/evaluating a flight. No rendering, ROS,
JAX, or network is involved in hardware evaluation.
"""

from __future__ import annotations

import math
import json
from dataclasses import asdict, dataclass, field
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np

from sim.codesign_sim.drone_model import DroneDesign, Gate, Track, build_mjcf
from task2drone.models import EvaluationRequest, EvaluationResult, JsonModel, Metrics, MissionSpec, ResolvedVehicle
from task2drone.feasibility import screen, static_violations
from task2drone.provenance import provenance
from task2drone.tracks import track_profile

BACKEND = "alan-mujoco-4.0.0-v3"
LEGACY_BACKEND = "alan-mujoco-4.0.0-v2"
FIDELITY = "rigid-body-estimated-energy-v1"
ENVIRONMENT = "alan_figure8_v1"
NATIVE_FAILURES = frozenset(("INVALID_STATE", "SIMULATOR_ERROR"))


def vehicle_to_design(vehicle: ResolvedVehicle) -> DroneDesign:
    """Map geometry/thrust; visual component masses sum to the canonical mass.

    Component mass allocation is a rendering approximation using Alan's default
    proportions. Explicit aggregate inertia in vehicle_mjcf owns the dynamics.
    FRD -> forward/left/up is diag(1,-1,-1); diagonal inertia is unchanged.
    """
    vehicle.__post_init__()
    scale = vehicle.total_mass_kg / 0.556
    return DroneDesign(
        arm_length=vehicle.arm_length_m, core_mass=0.38 * scale,
        motor_mass=0.032 * scale, arm_mass=0.012 * scale,
        prop_radius=vehicle.propeller_diameter_m / 2,
        max_thrust=vehicle.total_max_thrust_n / 4,
    )


def vehicle_mjcf(vehicle: ResolvedVehicle, track: Track | None = None) -> str:
    root = ET.fromstring(build_mjcf(vehicle_to_design(vehicle), track, start_pos=(0, -3, 0.1)))
    quad = root.find("./worldbody/body[@name='quad']")
    ET.SubElement(quad, "inertial", {
        "pos": "0 0 0", "mass": repr(vehicle.total_mass_kg),
        "diaginertia": " ".join(repr(x) for x in vehicle.inertia_diagonal_kg_m2),
    })
    # Evaluation uses physical gate collisions. Alan's visual demo keeps its
    # original noncolliding gates unless this adapter's XML is explicitly used.
    for name in ("gate", "gate_post", "prop_ccw", "prop_cw"):
        geom = root.find(f"./default/default[@class='{name}']/geom")
        geom.set("contype", "1")
        geom.set("conaffinity", "1")
    return ET.tostring(root, encoding="unicode")


class GateRaceTracker:
    """Ordered gate 0..N-1..0 completion, with interpolated plane crossings.

    Apertures use the gate's local lateral/vertical axes. A conservative airframe
    radius is subtracted from the opening. Wrong-way or out-of-aperture crossings
    do not count. An in-aperture out-of-order crossing invalidates the attempt.
    """

    def __init__(self, gates: list[Gate], clearance_m: float = 0):
        if not gates or not math.isfinite(clearance_m) or clearance_m < 0:
            raise ValueError("nonempty gates and nonnegative finite clearance required")
        self.gates = gates
        self.clearance_m = clearance_m
        self.passed: list[tuple[float, int]] = []
        self.failure_code: str | None = None
        self.lap_time_s: float | None = None
        self.lap_energy_wh: float | None = None
        self.finish_time_s: float | None = None
        self.finish_energy_wh: float | None = None
        self._first_time: float | None = None
        self._first_energy: float | None = None

    def update(self, previous, current, t0: float, t1: float, e0: float, e1: float) -> None:
        if self.failure_code or self.lap_time_s is not None:
            return
        before, after = np.asarray(previous), np.asarray(current)
        crossings = []
        for index, gate in enumerate(self.gates):
            normal = np.array([math.cos(gate.yaw), math.sin(gate.yaw), 0])
            lateral = np.array([-math.sin(gate.yaw), math.cos(gate.yaw), 0])
            a = float((before - gate.pos) @ normal)
            b = float((after - gate.pos) @ normal)
            if not a < 0 <= b:
                continue
            fraction = -a / (b - a)
            offset = before + fraction * (after - before) - gate.pos
            half_opening = gate.inner / 2 - self.clearance_m
            if half_opening <= 0 or abs(offset @ lateral) > half_opening or abs(offset[2]) > half_opening:
                continue
            crossings.append((fraction, index))
        for fraction, index in sorted(crossings):
            expected = len(self.passed) % len(self.gates)
            if index != expected:
                self.failure_code = "GATE_ORDER"
                return
            time_s = t0 + fraction * (t1 - t0)
            energy_wh = e0 + fraction * (e1 - e0)
            self.passed.append((time_s, index))
            if self._first_time is None:
                self._first_time, self._first_energy = time_s, energy_wh
            elif len(self.passed) == len(self.gates) + 1:
                self.lap_time_s = time_s - self._first_time
                self.lap_energy_wh = energy_wh - self._first_energy
                self.finish_time_s, self.finish_energy_wh = time_s, energy_wh
                return


@dataclass(frozen=True)
class RaceSettings(JsonModel):
    min_lap_time_s: float = 4.0
    max_lap_time_s: float = 8.0
    lap_time_step_s: float = 0.5
    max_wall_time_s: float = 90.0

    def __post_init__(self):
        super().__post_init__()
        if any(value <= 0 for value in asdict(self).values()):
            raise ValueError("race settings must be positive")
        if self.min_lap_time_s > self.max_lap_time_s:
            raise ValueError("minimum lap time exceeds maximum")
        if (self.max_lap_time_s - self.min_lap_time_s) / self.lap_time_step_s > 15:
            raise ValueError("race settings allow at most 16 reference paces")

    @property
    def paces(self) -> list[float]:
        count = int(math.floor((self.max_lap_time_s - self.min_lap_time_s) / self.lap_time_step_s + 1e-9)) + 1
        return [self.min_lap_time_s + i * self.lap_time_step_s for i in range(count)]


@dataclass(frozen=True)
class FlightOutcome(JsonModel):
    reference_lap_time_s: float
    success: bool
    lap_time_s: float | None
    lap_energy_wh: float | None
    flight_energy_wh: float
    sim_time_s: float
    failure_code: str | None
    failure_message: str | None
    gates_passed: list[tuple[float, int]]
    trajectory: list[tuple[float, float, float, float]] = field(default_factory=list)


def course_length_m(environment_id: str = ENVIRONMENT) -> float:
    path, _ = track_profile(environment_id).build()
    points = np.array([path.p(phase) for phase in np.linspace(0, 2 * math.pi, 4097)])
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def race_mission(*, max_cost_usd: float = 500.0, environment_id: str = ENVIRONMENT,
                 payload_mass_kg: float = 0.) -> MissionSpec:
    return MissionSpec("racing", environment_id, path_length_m=course_length_m(environment_id), payload_mass_kg=payload_mass_kg,
                       max_cost_usd=max_cost_usd, max_mass_kg=1.5, min_thrust_to_weight=2,
                       max_time_s=25.0)


def validate_request(request: EvaluationRequest) -> RaceSettings:
    request.__post_init__()
    if request.backend not in (BACKEND, LEGACY_BACKEND) or request.fidelity != FIDELITY:
        raise ValueError(f"MuJoCo adapter requires backend={BACKEND}, fidelity={FIDELITY}")
    if request.backend == LEGACY_BACKEND and (request.mission.environment_id != ENVIRONMENT
                                               or request.vehicle.model_version != "synthetic-fixture-v1"):
        raise ValueError("legacy backend version supports only the original synthetic environment")
    if request.mission.task_id != "racing":
        raise ValueError("MuJoCo adapter supports only racing environments")
    track_profile(request.mission.environment_id)
    if not math.isclose(request.mission.path_length_m, course_length_m(request.mission.environment_id), abs_tol=0.01):
        raise ValueError("mission path_length_m does not match the figure-eight environment")
    unknown = request.inner_loop_settings.keys() - RaceSettings.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"unknown race settings: {sorted(unknown)}")
    return RaceSettings.from_dict(request.inner_loop_settings)


def energy_model_id(vehicle: ResolvedVehicle) -> str:
    from task2drone.bench import bench_power_w, has_bench_propulsion
    if vehicle.model_version == "synthetic-fixture-v1" and not has_bench_propulsion(vehicle):
        return "synthetic_actuator_power_estimate_v1"
    # Validate known dataset identity and resolved peaks before creating physics.
    bench_power_w(vehicle, (0., 0., 0., 0.))
    return vehicle.model_version


def estimated_power_w(vehicle: ResolvedVehicle, rotor_thrusts) -> float:
    from task2drone.bench import bench_power_w, has_bench_propulsion
    if vehicle.model_version != "synthetic-fixture-v1" or has_bench_propulsion(vehicle):
        return bench_power_w(vehicle, rotor_thrusts)
    fractions = np.clip(np.asarray(rotor_thrusts) / (vehicle.total_max_thrust_n / 4), 0, 1)
    return float(vehicle.avionics_power_w + vehicle.propulsion_max_power_w * np.mean(fractions**1.5))


def ensure_runtime():
    import mujoco
    if mujoco.__version__ != "4.0.0":
        raise ValueError("This versioned adapter requires MuJoCo 4.0.0; update backend identity before porting")
    return mujoco


def create_sim(request: EvaluationRequest, reference_lap_time_s: float, *, plan=None):
    energy_model_id(request.vehicle)
    ensure_runtime()
    from sim.codesign_sim.sim import QuadSim
    path, track = track_profile(request.mission.environment_id).build()
    if plan is not None:
        plan.__post_init__()
        if not math.isclose(reference_lap_time_s, plan.reference_lap_time_s, abs_tol=1e-12):
            raise ValueError("plan/reference pace mismatch")
        if plan.corner_contraction:
            from sim.codesign_sim.trajectory import GatePath
            path = GatePath(path, plan.corner_contraction)
    sim = QuadSim(vehicle_to_design(request.vehicle), lap_time=reference_lap_time_s,
                  model_xml=vehicle_mjcf(request.vehicle, track), path=path, track=track)
    if plan is not None:
        from sim.codesign_sim.controller import QuadController
        from sim.codesign_sim.tracking_controller import TrackingController
        controller = TrackingController if plan.feedforward_scale else QuadController
        extras = {"feedforward_scale": plan.feedforward_scale} if plan.feedforward_scale else {}
        sim.ctrl = controller(sim.model, sim.design, kp=plan.kp, kd=plan.kd, k_att=plan.k_att,
                              k_rate=np.array([plan.k_rate_rp, plan.k_rate_rp, plan.k_rate_yaw]), **extras)
        if plan.gate_slowdown:
            from sim.codesign_sim.trajectory import GateTimedReference
            sim.ref = GateTimedReference(path, (0, -3, .1), lap_time=reference_lap_time_s,
                                         slowdown=plan.gate_slowdown)
    return sim


def run_flight(request: EvaluationRequest, reference_lap_time_s: float, *, record: bool = False,
               deadline: float | None = None, plan=None, telemetry: dict | None = None,
               simulation=None) -> FlightOutcome:
    """Score a fresh flight, optionally using a prebuilt plant and controller."""
    mujoco = ensure_runtime()
    try:
        sim = simulation if simulation is not None else (
            create_sim(request, reference_lap_time_s) if plan is None
            else create_sim(request, reference_lap_time_s, plan=plan))
    except mujoco.FatalError as exc:
        return FlightOutcome(reference_lap_time_s, False, None, None, 0., 0.,
                             "SIMULATOR_ERROR", f"Native simulator initialization failure: {exc}", [])
    tracker = GateRaceTracker(sim.track.gates, clearance_m=sim.design.arm_length + sim.design.prop_radius)
    vehicle, mission = request.vehicle, request.mission
    usable_energy = vehicle.battery_energy_wh * (1 - mission.energy_reserve_fraction)
    floor_id = sim.model.geom("floor").id
    gate_bodies = {sim.model.body(f"gate{i}").id for i in range(6)}
    energy = 0.0
    trajectory = []
    error_sum = error_max = saturated = samples = 0
    last_valid_time = None
    failure_code, failure_message = "LAP_INCOMPLETE", "Ordered lap did not complete before the flight deadline"
    # Startup allowance is fixed for the common takeoff/ramp controller; lap
    # deadline is separately checked against the measured gate-to-gate interval.
    while sim.t < mission.max_time_s + 10:
        if deadline is not None and perf_counter() >= deadline:
            failure_code, failure_message = "ROLLOUT_TIMEOUT", "Evaluator wall-time budget expired"
            break
        p0, t0, e0 = sim.data.qpos[:3].copy(), float(sim.t), energy
        try:
            sim.step()
        except mujoco.FatalError as exc:
            failure_code, failure_message = "SIMULATOR_ERROR", f"Native solver failure: {exc}"
            last_valid_time = t0
            break
        bad_warning = any(sim.data.warning[getattr(mujoco.mjtWarning, name)].number
                          for name in ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL"))
        if (bad_warning or not np.isfinite(sim.data.qpos).all()
                or not np.isfinite(sim.data.qvel).all() or not np.isfinite(sim.data.act).all()):
            failure_code, failure_message = "INVALID_STATE", "Simulator returned a nonfinite state"
            last_valid_time = t0
            break
        energy += estimated_power_w(vehicle, sim.data.act) * (sim.t - t0) / 3600
        if telemetry is not None and int(round(sim.t / sim.model.opt.timestep)) % 10 == 0:
            error = float(np.linalg.norm(sim.data.qpos[:3] - sim.ref(float(sim.t))[0]))
            error_sum += error**2
            error_max = max(error_max, error)
            saturated += int(np.any(sim.data.ctrl >= .99 * sim.design.max_thrust))
            samples += 1
        if record and (int(round(sim.t / sim.model.opt.timestep)) % 10 == 0):
            trajectory.append((float(sim.t), *map(float, sim.data.qpos[:3])))
        collision = False
        for contact in sim.data.contact[:sim.data.ncon]:
            bodies = {int(sim.model.geom_bodyid[contact.geom1]), int(sim.model.geom_bodyid[contact.geom2])}
            if bodies & gate_bodies or (sim.t > 2 and floor_id in (contact.geom1, contact.geom2)):
                collision = True
                break
        if collision:
            failure_code, failure_message = "COLLISION", "Drone contacted a gate or the ground after takeoff"
            break
        tracker.update(p0, sim.data.qpos[:3], t0, float(sim.t), e0, energy)
        if tracker.finish_energy_wh is not None:
            energy = tracker.finish_energy_wh
            if record:
                fraction = (tracker.finish_time_s - t0) / (sim.t - t0)
                finish = p0 + fraction * (sim.data.qpos[:3] - p0)
                trajectory = [point for point in trajectory if point[0] < tracker.finish_time_s]
                trajectory.append((tracker.finish_time_s, *map(float, finish)))
        if energy > usable_energy:
            failure_code, failure_message = "ENERGY_LIMIT", "Estimated full-flight energy exceeds usable battery energy"
            break
        if tracker.failure_code:
            failure_code, failure_message = tracker.failure_code, "Drone crossed gates out of order"
            break
        if tracker.lap_time_s is not None:
            if tracker.lap_time_s > mission.max_time_s:
                failure_code, failure_message = "TIME_LIMIT", "Measured lap exceeds mission time limit"
            else:
                failure_code = failure_message = None
            break
    if telemetry is not None:
        telemetry.update({"tracking_rms_m": math.sqrt(error_sum / max(1, samples)),
                          "tracking_max_m": error_max, "saturation_fraction": saturated / max(1, samples)})
    return FlightOutcome(reference_lap_time_s, failure_code is None, tracker.lap_time_s,
                         tracker.lap_energy_wh, energy,
                         tracker.finish_time_s if tracker.finish_time_s is not None else
                         last_valid_time if last_valid_time is not None else float(sim.t),
                         failure_code, failure_message,
                         tracker.passed, trajectory)


def flight_screen(request: EvaluationRequest) -> EvaluationResult | None:
    rejected = screen(request)
    if rejected is not None:
        return rejected
    opening_violation = (2 * request.vehicle.arm_length_m + request.vehicle.propeller_diameter_m
                         + .01 - track_profile(request.mission.environment_id).minimum_opening_m)
    if opening_violation > 0 and request.backend != LEGACY_BACKEND:
        return EvaluationResult(
            status="infeasible", metrics=Metrics(request.vehicle.cost_usd, request.vehicle.total_mass_kg, False),
            constraint_violations={**static_violations(request.vehicle, request.mission),
                                   "static.gate_clearance_m": opening_violation},
            provenance=provenance(request), failure_code="GATE_CLEARANCE",
            failure_message="Conservative airframe envelope plus 5 mm per side does not fit the smallest opening",
        )
    clearance_violation = 0.005 - (math.sqrt(2) * request.vehicle.arm_length_m
                                    - request.vehicle.propeller_diameter_m)
    if clearance_violation > 0:
        return EvaluationResult(
            status="infeasible", metrics=Metrics(request.vehicle.cost_usd, request.vehicle.total_mass_kg, False),
            constraint_violations={**static_violations(request.vehicle, request.mission),
                                   "static.propeller_clearance_m": clearance_violation},
            provenance=provenance(request), failure_code="PROPELLER_CLEARANCE",
            failure_message="Adjacent propellers require at least 5 mm clearance",
        )
    return None


class MujocoTaskEvaluator:
    def __init__(self):
        self.physics_rollouts = 0

    def evaluate(self, request: EvaluationRequest) -> EvaluationResult:
        settings = validate_request(request)
        model_id = energy_model_id(request.vehicle)
        rejected = flight_screen(request)
        if rejected is not None:
            return rejected
        mujoco = ensure_runtime()
        started = perf_counter()
        deadline = started + settings.max_wall_time_s
        flights = []
        for pace in settings.paces:
            if perf_counter() >= deadline:
                break
            flights.append(run_flight(request, pace, deadline=deadline))
            self.physics_rollouts += 1
            if flights[-1].failure_code == "ROLLOUT_TIMEOUT" or flights[-1].failure_code in NATIVE_FAILURES:
                break
        completed = [flight for flight in flights if flight.success]
        native_code = next((f.failure_code for f in flights if f.failure_code in NATIVE_FAILURES), None)
        numerical_failure = native_code is not None
        timed_out = not numerical_failure and (len(flights) < len(settings.paces)
                                               or any(f.failure_code == "ROLLOUT_TIMEOUT" for f in flights))
        selected = min(completed, key=lambda f: f.lap_time_s) if completed else max(
            flights, key=lambda f: len(f.gates_passed), default=None)
        success = bool(completed) and not timed_out and not numerical_failure
        violations = static_violations(request.vehicle, request.mission)
        if selected is not None:
            violations.update({
                "mission.ordered_gates": float(max(0, 7 - len(selected.gates_passed))),
                "mission.energy_wh": selected.flight_energy_wh - request.vehicle.battery_energy_wh
                * (1 - request.mission.energy_reserve_fraction),
                "mission.time_s": (selected.lap_time_s if selected.lap_time_s is not None else selected.sim_time_s)
                - request.mission.max_time_s,
                "mission.safety": float(selected.failure_code in ("COLLISION", "INVALID_STATE", "GATE_ORDER")),
            })
        return EvaluationResult(
            status="failed" if numerical_failure else "timeout" if timed_out else "ok",
            metrics=Metrics(request.vehicle.cost_usd, request.vehicle.total_mass_kg, success,
                            selected.lap_time_s if selected and selected.lap_time_s is not None else selected.sim_time_s if selected else None,
                            selected.lap_energy_wh if selected and selected.lap_energy_wh is not None else selected.flight_energy_wh if selected else None),
            constraint_violations=violations, provenance=provenance(request),
            failure_code=None if success else native_code if numerical_failure else "ROLLOUT_TIMEOUT" if timed_out else selected.failure_code,
            failure_message=None if success else "Numerical solver failure leaves the reference grid incomplete" if numerical_failure
            else "Evaluator wall-time budget expired" if timed_out else selected.failure_message,
            diagnostics={
                "energy_model": model_id,
                "simulator": f"MuJoCo {mujoco.__version__}; Alan's fixed-gain controller",
                "seed_policy": "Deterministic; seed retained in provenance, no injected disturbances",
                "rollouts": json.dumps([asdict(flight) for flight in flights], sort_keys=True),
                "selected_flight": json.dumps(asdict(selected) if selected else None, sort_keys=True),
                "reference_paces_s": json.dumps(settings.paces),
            },
        )
