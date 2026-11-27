"""MuJoCo pickup, ordered-gate carry, dropoff and return with centered rigid cargo."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np

from sim.codesign_sim.track import _smoothstep
from sim.codesign_sim.trajectory import GatePath, GateTimedReference
from .adapters.mujoco import (
    GateRaceTracker, NATIVE_FAILURES, energy_model_id, ensure_runtime, estimated_power_w,
    vehicle_mjcf, vehicle_to_design,
)
from .catalog import build_vehicle
from .evaluation import validate_response
from .feasibility import static_violations
from .inner import FlightPlan
from .models import EvaluationRequest, EvaluationResult, JsonModel, Metrics, MissionSpec
from .provenance import provenance
from .tracks import gap_environment_id, track_profile

BACKEND = "alan-mujoco-4.0.0-delivery-v1"
FIDELITY = "centered-rigid-cargo-estimated-energy-v1"
TASK = "pickup-deliver-return-v1"
START = (0., -3., .1)
PICKUP = (0., -2.5, 2.)
HOME = (0., -3., 1.)
_EXPECTED_DWELLS = (
    ("pickup_dwell_started", "payload_attached"),
    ("delivery_dwell_started", "payload_detached"),
    ("home_dwell_started", "mission_complete"),
)
COMPLETE_EVENTS = (
    "takeoff", *_EXPECTED_DWELLS[0], *(f"gate_{i}" for i in range(6)),
    *_EXPECTED_DWELLS[1], *_EXPECTED_DWELLS[2],
)


@dataclass(frozen=True)
class DeliverySettings(JsonModel):
    plan: FlightPlan
    payload_density_kg_m3: float = 300.
    dwell_s: float = 2.
    position_tolerance_m: float = .2
    speed_tolerance_m_s: float = .2
    max_wall_time_s: float = 90.
    source_request_id: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if min(self.payload_density_kg_m3, self.dwell_s, self.position_tolerance_m,
               self.speed_tolerance_m_s, self.max_wall_time_s) <= 0:
            raise ValueError("density, dwell, tolerances and wall-time budget must be positive")
        if self.source_request_id is not None and (
            len(self.source_request_id) != 64
            or any(c not in "0123456789abcdef" for c in self.source_request_id)
        ):
            raise ValueError("source_request_id must be a SHA-256 request identifier")

    def to_flat(self) -> dict:
        values = self.to_dict()
        values["plan"] = self.plan.to_json()
        return {key: value for key, value in values.items() if value is not None}


def payload_side_m(payload_mass_kg: float, density_kg_m3: float) -> float:
    return math.cbrt(payload_mass_kg / density_kg_m3)


def _payload_moment(mass_kg: float, settings: DeliverySettings) -> float:
    return mass_kg * payload_side_m(mass_kg, settings.payload_density_kg_m3)**2 / 6


def _airframe_radius_m(vehicle) -> float:
    # The rotor disks reach furthest from the body origin. Include their body-z
    # offset and thickness; allow for the 10 um quantization of the MJCF arms.
    return max(.081, math.hypot(vehicle.arm_length_m + vehicle.propeller_diameter_m / 2
                               + .00006, .032))


def loaded_radius_m(vehicle, settings: DeliverySettings) -> float:
    cube_radius = math.sqrt(3) * payload_side_m(vehicle.payload_mass_kg,
                                                settings.payload_density_kg_m3) / 2
    return max(_airframe_radius_m(vehicle), cube_radius)


def _dry_vehicle(vehicle, settings):
    moment = _payload_moment(vehicle.payload_mass_kg, settings)
    return replace(vehicle, total_mass_kg=vehicle.total_mass_kg - vehicle.payload_mass_kg,
                   payload_mass_kg=0., inertia_diagonal_kg_m2=tuple(
                       inertia - moment for inertia in vehicle.inertia_diagonal_kg_m2))


@lru_cache(maxsize=32)
def _route_length_m(environment_id: str) -> float:
    path, _ = track_profile(environment_id).build()
    points = np.array([path.p(phi) for phi in np.linspace(0., math.tau, 4097)])
    entry = np.linalg.norm(np.diff(np.array([START, PICKUP, tuple(points[0])]), axis=0), axis=1)
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
                 + entry.sum() + np.linalg.norm(points[-1] - HOME))


def delivery_mission(*, payload_mass_kg: float = .3, gap_width_m: float = .43,
                     max_cost_usd: float = 300., max_mass_kg: float = 1.5,
                     max_time_s: float = 40.) -> MissionSpec:
    environment = gap_environment_id(gap_width_m)
    return MissionSpec(TASK, environment, _route_length_m(environment), payload_mass_kg,
                       max_cost_usd, max_mass_kg, 2., .10, max_time_s)


def build_delivery_request(candidate, mission, catalog, settings: DeliverySettings, *,
                           seed: int = 0) -> EvaluationRequest:
    """Build the dry airframe with the catalog and add analytical cube inertia."""
    dry = build_vehicle(candidate, replace(mission, payload_mass_kg=0.), catalog)
    payload = mission.payload_mass_kg
    moment = _payload_moment(payload, settings)
    loaded = replace(dry, total_mass_kg=dry.total_mass_kg + payload, payload_mass_kg=payload,
                     inertia_diagonal_kg_m2=tuple(i + moment for i in dry.inertia_diagonal_kg_m2))
    request = EvaluationRequest(loaded, mission, seed, BACKEND, FIDELITY, settings.to_flat())
    parse_settings(request)
    return request


def parse_settings(request: EvaluationRequest) -> DeliverySettings:
    request.__post_init__()
    if (request.backend, request.fidelity, request.mission.task_id) != (BACKEND, FIDELITY, TASK):
        raise ValueError("delivery backend, fidelity and task identity must match")
    mission = request.mission
    if not mission.environment_id.startswith("technical_gap_v1:"):
        raise ValueError("delivery requires a versioned technical gap environment")
    if mission.payload_mass_kg <= 0:
        raise ValueError("delivery requires positive payload mass")
    if not math.isclose(mission.path_length_m, _route_length_m(mission.environment_id), abs_tol=.01):
        raise ValueError("path_length_m must describe the complete nominal delivery route")
    values = dict(request.inner_loop_settings)
    plan_text = values.get("plan")
    if not isinstance(plan_text, str):
        raise ValueError("delivery settings require a JSON-encoded FlightPlan")
    values["plan"] = json.loads(plan_text)
    settings = DeliverySettings.from_dict(values)
    _dry_vehicle(request.vehicle, settings)
    return settings


class CarryReference(GateTimedReference):
    """Carry reference with zero velocity and acceleration at both endpoints."""

    def __init__(self, path, plan: FlightPlan):
        super().__init__(path, path.p(0), lap_time=plan.reference_lap_time_s,
                         takeoff_time=0., slowdown=plan.gate_slowdown)
        braking_phase = .6
        cruise_end_phase = math.tau - braking_phase
        self.tr = min(self.tr, cruise_end_phase / self.w)
        self.brake_start_s = cruise_end_phase / self.w + self.tr / 2
        self.brake_s = 2 * braking_phase / self.w
        self.finish_s = self.brake_start_s + self.brake_s

    def phase(self, t):
        if t <= self.brake_start_s:
            return super().phase(t)
        if t >= self.finish_s:
            return math.tau, 0., 0.
        u = (self.finish_s - t) / self.brake_s
        smooth, first, _ = _smoothstep(u)
        integral = 2.5*u**4 - 3*u**5 + u**6
        phi = math.tau - self.w * self.brake_s * integral
        speed = self.w * smooth
        acceleration = -self.w * first / self.brake_s
        a = self.slowdown
        derivative = 1 + a * math.cos(6 * phi)
        return (phi + a * math.sin(6 * phi) / 6, derivative * speed,
                derivative * acceleration - 6 * a * math.sin(6 * phi) * speed**2)


def _point_reference(source, goal, duration_s):
    source = np.asarray(source)
    delta = np.asarray(goal) - source

    def reference(t):
        s, ds, dds = _smoothstep(t / duration_s)
        return (source + s*delta, ds/duration_s*delta, dds/duration_s**2*delta)

    return reference


@dataclass(frozen=True)
class DeliverySample(JsonModel):
    time_s: float
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]
    attitude_wxyz: tuple[float, float, float, float]
    energy_wh: float
    phase: str
    loaded: bool


@dataclass(frozen=True)
class DeliveryEvent(JsonModel):
    name: str
    time_s: float
    position_m: tuple[float, float, float]
    speed_m_s: float
    energy_wh: float
    loaded: bool
    mass_kg: float
    gate_clearance_m: float | None = None


@dataclass(frozen=True)
class DeliveryOutcome(JsonModel):
    success: bool
    time_s: float
    energy_wh: float
    battery_remaining_wh: float
    reserve_margin_wh: float
    final_phase: str
    failure_code: str | None
    failure_message: str | None
    events: list[DeliveryEvent]
    trajectory: list[DeliverySample] = field(default_factory=list)


class DeliveryFlight:
    """Native integration with deterministic pickup, carry and return transitions."""

    def __init__(self, request: EvaluationRequest):
        from sim.codesign_sim.controller import QuadController
        from sim.codesign_sim.sim import QuadSim
        from sim.codesign_sim.tracking_controller import TrackingController

        self.request = request
        self.settings = settings = parse_settings(request)
        self.mj = ensure_runtime()
        self.dry = _dry_vehicle(request.vehicle, settings)
        self.loaded = True  # The attached geom must be compiled as collidable.
        path, track = track_profile(request.mission.environment_id).build()
        path = GatePath(path, settings.plan.corner_contraction)
        self.carry = CarryReference(path, settings.plan)
        self.goal = path.p(math.tau)
        self.legs = (
            ("pickup", _point_reference(START, PICKUP, 2.8), 2.8, PICKUP),
            ("ingress", _point_reference(PICKUP, path.p(0.), 2.4), 2.4, None),
            ("carry", self.carry, self.carry.finish_s, self.goal),
            ("return", _point_reference(self.goal, HOME, 3.4), 3.4, HOME),
        )

        xml = ET.fromstring(vehicle_mjcf(request.vehicle, track))
        body = xml.find("./worldbody/body[@name='quad']")
        half = payload_side_m(request.vehicle.payload_mass_kg, settings.payload_density_kg_m3) / 2
        ET.SubElement(body, "geom", name="carried_payload", type="box", mass="0",
                      size=f"{half!r} {half!r} {half!r}", rgba="1 .78 .16 1",
                      contype="1", conaffinity="1")
        self.sim = QuadSim(vehicle_to_design(self.dry), settings.plan.reference_lap_time_s,
                           track=track, path=path, model_xml=ET.tostring(xml, encoding="unicode"))
        self.body = self.sim.model.body("quad").id
        self.payload = self.sim.model.geom("carried_payload").id
        self.floor = self.sim.model.geom("floor").id
        self.gate_bodies = {self.sim.model.body(f"gate{i}").id for i in range(len(track.gates))}
        self.scratch = self.mj.MjData(self.sim.model)
        self.set_payload(False)
        plan = settings.plan
        controller = TrackingController if plan.feedforward_scale else QuadController
        extras = {"feedforward_scale": plan.feedforward_scale} if plan.feedforward_scale else {}
        self.sim.ctrl = controller(self.sim.model, self.sim.design, kp=plan.kp, kd=plan.kd,
                                   k_att=plan.k_att, k_rate=np.array([plan.k_rate_rp, plan.k_rate_rp,
                                                                    plan.k_rate_yaw]), **extras)
        self.tracker = GateRaceTracker(track.gates, clearance_m=loaded_radius_m(request.vehicle, settings))
        self.leg_index = 0
        self.leg_start_s = 0.
        self.dwell_start = None
        self.energy_wh = 0.
        self.trajectory = []
        self.events = [self._event("takeoff")]
        self.failure_code = self.failure_message = None

    @property
    def phase(self) -> str:
        if self.leg_index == len(self.legs):
            return "complete"
        return self.legs[self.leg_index][0]

    @property
    def active_vehicle(self):
        return self.request.vehicle if self.loaded else self.dry

    def set_payload(self, attached: bool) -> None:
        if attached == self.loaded:
            return
        self.loaded = attached
        vehicle = self.active_vehicle
        model, data = self.sim.model, self.sim.data
        model.body_mass[self.body] = vehicle.total_mass_kg
        model.body_inertia[self.body] = vehicle.inertia_diagonal_kg_m2
        model.geom_contype[self.payload] = model.geom_conaffinity[self.payload] = int(attached)
        model.geom_rgba[self.payload, 3] = float(attached)
        # mj_setConst works at qpos0 and can overwrite its data. Rebuild constants
        # with a dedicated work buffer, keeping the live native integration state.
        self.mj.mj_setConst(model, self.scratch)
        self.mj.mj_forward(model, data)
        # Both inertias are diagonal about the same body-frame origin. The
        # motor layout, throttle filters and controller heading history persist.
        self.sim.ctrl.mass = vehicle.total_mass_kg
        self.sim.ctrl.J = np.diag(vehicle.inertia_diagonal_kg_m2)

    def _event(self, name):
        data = self.sim.data
        return DeliveryEvent(name, float(data.time), tuple(map(float, data.qpos[:3])),
                             float(np.linalg.norm(data.qvel[:3])), self.energy_wh,
                             self.loaded, self.active_vehicle.total_mass_kg)

    def _sample(self):
        data = self.sim.data
        sample = DeliverySample(float(data.time), tuple(map(float, data.qpos[:3])),
                                tuple(map(float, data.qvel[:3])), tuple(map(float, data.qpos[3:7])),
                                self.energy_wh, self.phase, self.loaded)
        if self.trajectory and self.trajectory[-1].time_s == sample.time_s:
            self.trajectory[-1] = sample
        else:
            self.trajectory.append(sample)

    def _fail(self, code, message):
        self.failure_code, self.failure_message = code, message

    def _collision(self):
        model, data = self.sim.model, self.sim.data
        for contact in data.contact[:data.ncon]:
            geoms = contact.geom
            if self.floor in geoms or any(int(model.geom_bodyid[g]) in self.gate_bodies for g in geoms):
                touched = "payload" if self.payload in geoms else "airframe"
                self._fail("COLLISION", f"The {touched} contacted a gate or floor during {self.phase}")
                return True
        return False

    def _update_gates(self, p0, v0, t0, e0):
        tracker, data = self.tracker, self.sim.data
        if not self.loaded or len(tracker.passed) >= len(tracker.gates):
            return
        old_count = len(tracker.passed)
        tracker.update(p0, data.qpos[:3], t0, data.time, e0, self.energy_wh)
        for time_s, index in tracker.passed[old_count:]:
            fraction = (time_s - t0) / (data.time - t0)
            position = p0 + fraction * (data.qpos[:3] - p0)
            velocity = v0 + fraction * (data.qvel[:3] - v0)
            gate = tracker.gates[index]
            offset = position - gate.pos
            lateral = offset @ np.array([-math.sin(gate.yaw), math.cos(gate.yaw), 0.])
            margin = gate.inner/2 - tracker.clearance_m - max(abs(lateral), abs(offset[2]))
            self.events.append(DeliveryEvent(
                f"gate_{index}", float(time_s), tuple(map(float, position)), float(np.linalg.norm(velocity)),
                e0 + fraction * (self.energy_wh - e0), True, self.active_vehicle.total_mass_kg, float(margin)))
        if tracker.failure_code:
            self._fail(tracker.failure_code, "A loaded gate crossing was out of order")

    def _advance_phase(self):
        phase, _, duration_s, goal = self.legs[self.leg_index]
        data = self.sim.data
        if data.time - self.leg_start_s + 1e-10 < duration_s:
            return
        if phase == "ingress":
            self.leg_index += 1
            self.leg_start_s = float(data.time)
            return
        if phase == "carry" and len(self.tracker.passed) != len(self.tracker.gates):
            self._fail("GATES_INCOMPLETE", "The carry reference ended before all six gates were accepted")
            return
        settings = self.settings
        inside = np.linalg.norm(data.qpos[:3] - goal) <= settings.position_tolerance_m
        slow = np.linalg.norm(data.qvel[:3]) < settings.speed_tolerance_m_s
        if not (inside and slow):
            self.dwell_start = None
            return
        dwell_index = {"pickup": 0, "carry": 1, "return": 2}[phase]
        start_name, end_name = _EXPECTED_DWELLS[dwell_index]
        if self.dwell_start is None:
            self.dwell_start = self._event(start_name)
        if data.time - self.dwell_start.time_s + 1e-9 < settings.dwell_s:
            return

        self.events.append(self.dwell_start)
        if phase != "return":
            self.set_payload(phase == "pickup")
        self.events.append(self._event(end_name))
        # An attachment can introduce a contact at the same pose.
        if self._collision():
            return
        self.dwell_start = None
        self.leg_index += 1
        self.leg_start_s = float(data.time)

    def run(self, *, record=False, deadline=None) -> DeliveryOutcome:
        model, data = self.sim.model, self.sim.data
        vehicle, mission = self.request.vehicle, self.request.mission
        usable = vehicle.battery_energy_wh * (1 - mission.energy_reserve_fraction)
        dt = float(model.opt.timestep)
        valid_time = 0.
        warnings = [getattr(self.mj.mjtWarning, name) for name in
                    ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL")]
        if record:
            self._sample()
        tick = 0
        while self.phase != "complete" and not self.failure_code:
            if data.time + dt > mission.max_time_s:
                self._fail("MISSION_TIME_LIMIT", f"Mission deadline reached in {self.phase}")
                break
            if deadline is not None and perf_counter() >= deadline:
                self._fail("ROLLOUT_TIMEOUT", "Delivery wall-time budget expired")
                break
            p0, v0 = data.qpos[:3].copy(), data.qvel[:3].copy()
            t0, e0 = float(data.time), self.energy_wh
            reference = self.legs[self.leg_index][1]
            try:
                data.ctrl[:] = self.sim.ctrl(data, reference(t0 - self.leg_start_s))
                self.mj.mj_step(model, data)
                state_ok = (not any(data.warning[w].number for w in warnings)
                            and all(np.isfinite(a).all() for a in (data.qpos, data.qvel, data.act)))
                if not state_ok:
                    self._fail("INVALID_STATE", f"Invalid native state during {self.phase}")
                    break
                valid_time = float(data.time)
                self.energy_wh += estimated_power_w(vehicle, data.act) * (data.time - t0) / 3600
                # mj_step can leave contacts at the pre-integration pose.
                # Refresh them before scoring the integrated pose or advancing a phase.
                self.mj.mj_fwdPosition(model, data)
                if not self._collision():
                    if self.energy_wh > usable:
                        self._fail("ENERGY_LIMIT", f"Estimated battery use breached reserve in {self.phase}")
                    else:
                        self._update_gates(p0, v0, t0, e0)
                        if not self.failure_code:
                            self._advance_phase()
                tick += 1
                if record and tick % 10 == 0:
                    self._sample()
            except self.mj.FatalError as exc:
                self._fail("SIMULATOR_ERROR", f"Native solver failure during {self.phase}: {exc}")
        if record and self.failure_code not in NATIVE_FAILURES:
            self._sample()
        return DeliveryOutcome(
            self.phase == "complete" and self.failure_code is None, valid_time, self.energy_wh,
            vehicle.battery_energy_wh - self.energy_wh, usable - self.energy_wh, self.phase,
            self.failure_code, self.failure_message, self.events, self.trajectory)


class DeliveryTaskEvaluator:
    """Evaluate one explicit delivery plan; count physics separately from screens."""

    def __init__(self):
        self.physics_rollouts = 0

    def evaluate(self, request: EvaluationRequest) -> EvaluationResult:
        settings = parse_settings(request)
        vehicle, mission = request.vehicle, request.mission
        violations = delivery_violations(request, settings)
        codes = (("static.loaded_gate_clearance_m", "GATE_CLEARANCE"),
                 ("static.propeller_clearance_m", "PROPELLER_CLEARANCE"))
        positive = [key for key, violation in violations.items() if violation > 0]
        if positive:
            code = next((code for key, code in codes if key in positive), "STATIC_CONSTRAINT_VIOLATION")
            return EvaluationResult("infeasible", Metrics(vehicle.cost_usd, vehicle.total_mass_kg, False),
                                    violations, provenance(request), code,
                                    "Static limits exceeded: " + ", ".join(positive),
                                    diagnostics={"physics_rollouts": "0"})
        model_id, mj = energy_model_id(vehicle), ensure_runtime()
        deadline = perf_counter() + settings.max_wall_time_s
        self.physics_rollouts += 1
        try:
            outcome = DeliveryFlight(request).run(deadline=deadline)
        except mj.FatalError as exc:
            outcome = DeliveryOutcome(False, 0., 0., vehicle.battery_energy_wh,
                                      vehicle.battery_energy_wh * (1 - mission.energy_reserve_fraction),
                                      "pickup", "SIMULATOR_ERROR", f"Native initialization failure: {exc}", [])
        code = outcome.failure_code
        violations.update({
            "mission.required_gates": float(6 - sum(e.name.startswith("gate_") for e in outcome.events)),
            "mission.required_dwells": float(sum(not any(e.name == end for e in outcome.events)
                                                 for _, end in _EXPECTED_DWELLS)),
            "mission.energy_wh": -outcome.reserve_margin_wh,
            "mission.time_s": max(outcome.time_s - mission.max_time_s, 0.),
            "mission.safety": float(code in ("COLLISION", "GATE_ORDER", *NATIVE_FAILURES)),
        })
        return EvaluationResult(
            "failed" if code in NATIVE_FAILURES else "timeout" if code == "ROLLOUT_TIMEOUT" else "ok",
            Metrics(vehicle.cost_usd, vehicle.total_mass_kg, outcome.success, outcome.time_s, outcome.energy_wh),
            violations, provenance(request), code, outcome.failure_message,
            diagnostics={"energy_model": model_id, "physics_rollouts": "1",
                         "outcome": outcome.to_json(), "selected_plan": settings.plan.to_json(),
                         "seed_policy": "Deterministic nominal physics"},
        )


def delivery_violations(request: EvaluationRequest, settings: DeliverySettings) -> dict[str, float]:
    vehicle, mission = request.vehicle, request.mission
    return {
        **static_violations(vehicle, mission),
        "static.loaded_gate_clearance_m": 2 * loaded_radius_m(vehicle, settings) + .01
        - track_profile(mission.environment_id).minimum_opening_m,
        "static.propeller_clearance_m": .005 - (
            math.sqrt(2) * vehicle.arm_length_m - vehicle.propeller_diameter_m),
    }


@dataclass(frozen=True)
class DeliveryArtifact(JsonModel):
    request: EvaluationRequest
    result: EvaluationResult
    outcome: DeliveryOutcome
    schema_version: str = "1.0"

    def validate(self):
        parse_settings(self.request)
        validate_response(self.request, self.result)
        expected = DeliveryOutcome.from_json(self.result.diagnostics["outcome"])
        samples = self.outcome.trajectory
        if (not self.result.metrics.success or not self.outcome.success
                or [e.name for e in self.outcome.events] != list(COMPLETE_EVENTS)
                or expected != replace(self.outcome, trajectory=[])
                or self.result.metrics.time_s != self.outcome.time_s
                or self.result.metrics.energy_wh != self.outcome.energy_wh):
            raise ValueError("replay outcome contradicts the successful evaluated delivery")
        if (len(samples) < 2 or samples[0].time_s != 0. or samples[0].energy_wh != 0.
                or samples[-1].time_s != self.outcome.time_s or samples[-1].energy_wh != self.outcome.energy_wh
                or any(a.time_s >= b.time_s or a.energy_wh > b.energy_wh for a, b in zip(samples, samples[1:]))):
            raise ValueError("invalid delivery replay telemetry")


def load_delivery_artifact(path: Path) -> DeliveryArtifact:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        artifact = DeliveryArtifact.from_json(stream.read())
    artifact.validate()
    return artifact


def replay_delivery(request: EvaluationRequest, result: EvaluationResult) -> DeliveryArtifact:
    validate_response(request, result)
    if not result.metrics.success:
        raise ValueError("a delivery replay requires a successful evaluation")
    artifact = DeliveryArtifact(request, result, DeliveryFlight(request).run(record=True))
    artifact.validate()
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="fly one JSON-encoded delivery request")
    evaluate.add_argument("request", type=Path)
    evaluate.add_argument("--replay", type=Path, help="save a replay of a successful mission")
    replay = commands.add_parser("replay", help="check a saved successful mission by reflying its request")
    replay.add_argument("artifact", type=Path)
    replay.add_argument("--video", type=Path, help="render the reproduced telemetry to an MP4")
    args = parser.parse_args()
    try:
        if args.command == "evaluate":
            request = EvaluationRequest.from_json(args.request.read_text())
            result = DeliveryTaskEvaluator().evaluate(request)
            print(result.to_json())
            if args.replay:
                args.replay.write_text(replay_delivery(request, result).to_json() + "\n")
        else:
            artifact = load_delivery_artifact(args.artifact)
            reproduced = replay_delivery(artifact.request, artifact.result)
            if artifact.outcome != reproduced.outcome:
                raise ValueError("recorded trajectory differs from the reproduced flight")
            if args.video:
                from .delivery_video import render_video
                render_video(reproduced, args.video)
            print(json.dumps(artifact.result.metrics.to_dict(), sort_keys=True))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
