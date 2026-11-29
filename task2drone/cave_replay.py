"""Verify a saved cave path with native MuJoCo state-feedback control."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

from sim.codesign_sim.drone_model import Track

from .adapters.mujoco import ensure_runtime, vehicle_mjcf, vehicle_to_design
from .bench import bench_power_w
from .catalog import build_vehicle
from .cave import BACKEND, FIDELITY, CaveBehavior, cave_catalog, cave_mission, cave_settings, installed_power_w
from .cave_world import CaveSpec, CaveWorld
from .models import EvaluationRequest, ResolvedVehicle
from .provenance import identifier
from .cave_trajectory import SmoothWaypointReference


FLIGHT_FORMAT = "task2drone-cave-flight-v1"
NATIVE_FORMAT = "task2drone-cave-native-v1"
NATIVE_FIDELITY = "mujoco-4.0.0-retimed-estimated-waypoints-state-feedback-v1"
SMOOTH_FIDELITY = "mujoco-4.0.0-c2-measured-corridor-slew-heading-state-feedback-v2"
TURNOVER_S = 1.20
MAX_SPEED_M_S = 0.50
MAX_ACCELERATION_M_S2 = 1.50
SETTLE_S = 1.0
FINAL_ERROR_M = 0.25
FINAL_SPEED_M_S = 0.30
SMOOTH_TRACKING_LIMIT_M = 0.05
_COLLISION_GROUP = 3
_CUTAWAY_GROUP = 4


@dataclass(frozen=True)
class CaveFlightArtifact:
    request: EvaluationRequest
    spec: CaveSpec
    behavior: CaveBehavior
    estimated_path: np.ndarray
    source_sha256: str
    measured_cells: np.ndarray | None = None
    events: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class CaveNativeOutcome:
    request_id: str
    input_sha256: str
    success: bool
    failure_code: str | None
    failure_message: str | None
    time_s: float
    reference_time_s: float
    energy_wh: float
    usable_energy_wh: float
    final_error_m: float
    final_speed_m_s: float
    rms_tracking_error_m: float
    max_tracking_error_m: float
    saturation_fraction: float
    contact: dict | None
    trajectory: list[tuple[float, ...]]
    collision_boxes: int
    format: str = NATIVE_FORMAT
    fidelity: str = NATIVE_FIDELITY
    trajectory_columns: tuple[str, ...] = (
        "time_s", "x_m", "y_m", "z_m", "quat_w", "quat_x", "quat_y", "quat_z",
        "vx_m_s", "vy_m_s", "vz_m_s",
    )
    reference_metrics: dict[str, float] = field(default_factory=dict)


def load_artifact(path: Path) -> CaveFlightArtifact:
    """Load a completed measured-map rollout and pin its input file digest."""
    raw = Path(path).read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("format") != FLIGHT_FORMAT:
        raise ValueError(f"expected a {FLIGHT_FORMAT} artifact")
    request = EvaluationRequest.from_dict(payload["request"])
    spec = CaveSpec(**payload["spec"])
    behavior = CaveBehavior(**payload["behavior"])
    outcome = payload["outcome"]
    if not isinstance(outcome, dict) or outcome.get("success") is not True or outcome.get("failure_code") is not None:
        raise ValueError("native verification requires a successful cave path")
    if outcome.get("behavior") != asdict(behavior):
        raise ValueError("recorded and declared cave behaviors differ")
    if (
        request.backend != BACKEND or request.fidelity != FIDELITY
        or request.mission.environment_id != spec.identity
        or request.mission.task_id != f"cave_{spec.task}"
        or request.inner_loop_settings != cave_settings(spec)
        or request.mission != cave_mission(
            spec, budget_usd=request.mission.max_cost_usd, max_mass_kg=request.mission.max_mass_kg,
        )
    ):
        raise ValueError("cave request identity differs from the saved rollout")
    expected = build_vehicle(request.vehicle.components, request.mission, cave_catalog())
    if expected != request.vehicle:
        raise ValueError("saved vehicle differs from the resolved cave catalog assembly")
    path = np.asarray(outcome["estimated_trajectory"], dtype=float)
    if (
        path.ndim != 2 or path.shape[1] != 4 or len(path) < 2 or not np.isfinite(path).all()
        or path[0, 0] != 0 or np.any(np.diff(path[:, 0]) <= 0)
    ):
        raise ValueError("estimated_trajectory requires ordered finite (time, x, y, z) samples")
    if not np.allclose(path[0, 1:], CaveWorld.generate(spec).start, atol=1e-8, rtol=0.0):
        raise ValueError("recorded estimates do not start at the cave entry")
    path.setflags(write=False)
    cells=None
    if "map_cells" in outcome:
        cells=np.asarray(outcome["map_cells"])
        if cells.shape!=CaveWorld.generate(spec).shape or not np.isin(cells,(-1,0,1)).all():
            raise ValueError("recorded map must contain unknown/free/occupied cave voxels")
        cells=cells.astype(np.int8)
        cells.setflags(write=False)
    events=tuple((str(event["phase"]),float(event["time_s"])) for event in outcome.get("events",[]))
    if any(not math.isfinite(t) or t<0 for _,t in events):raise ValueError("invalid mission event time")
    return CaveFlightArtifact(request, spec, behavior, path, hashlib.sha256(raw).hexdigest(),cells,events)


def create_reference(artifact: CaveFlightArtifact,trajectory_mode="smooth"):
    if trajectory_mode=="legacy":return WaypointReference(artifact.estimated_path[:,1:])
    if trajectory_mode!="smooth":raise ValueError("trajectory mode must be smooth or legacy")
    if artifact.measured_cells is None:
        raise ValueError("smooth execution requires a saved measured map; use --trajectory legacy for older artifacts")
    stops=[];keep=[]
    for phase,time in artifact.events:
        i=int(np.clip(np.searchsorted(artifact.estimated_path[:,0],time,side="right")-1,0,len(artifact.estimated_path)-1))
        if phase=="first_bearing":keep.append(i)
        if phase=="target_confirmed_return":stops.append(i)
    vehicle=artifact.request.vehicle
    return SmoothWaypointReference(artifact.estimated_path[:,1:],cells=artifact.measured_cells,
        resolution=artifact.spec.resolution_m,radius=vehicle.arm_length_m+vehicle.propeller_diameter_m/2+.008,
        stop_indices=stops,keep_indices=keep)


class WaypointReference:
    """Piecewise straight segments with quintic rest-to-rest time scaling."""

    def __init__(self, waypoints: np.ndarray):
        points = np.asarray(waypoints, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("reference needs at least two finite XYZ waypoints")
        self.waypoints = points.copy()
        self.deltas = np.diff(self.waypoints, axis=0)
        distances = np.linalg.norm(self.deltas, axis=1)
        # max(u') = 1.875 and max(abs(u'')) = 10/sqrt(3) for quintic smoothstep.
        self.durations = np.maximum.reduce((
            np.full(len(distances), TURNOVER_S),
            1.875 * distances / MAX_SPEED_M_S,
            np.sqrt((10.0 / math.sqrt(3.0)) * distances / MAX_ACCELERATION_M_S2),
        ))
        self.times_s = np.concatenate(([0.0], np.cumsum(self.durations)))
        self.end_time_s = float(self.times_s[-1])
        self.zero = np.zeros(3)

    def __call__(self, time_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if time_s >= self.end_time_s:
            return self.waypoints[-1], self.zero, self.zero
        index = max(0, int(np.searchsorted(self.times_s, time_s, side="right")) - 1)
        duration = self.durations[index]
        u = max(0.0, (time_s - self.times_s[index]) / duration)
        position_scale = u**3 * (10.0 + u * (-15.0 + 6.0 * u))
        velocity_scale = 30.0 * u**2 * (1.0 - u)**2 / duration
        acceleration_scale = 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u) / duration**2
        delta = self.deltas[index]
        return self.waypoints[index] + position_scale * delta, velocity_scale * delta, acceleration_scale * delta


def merge_solid_voxels(solid: np.ndarray):
    """Yield half-open integer bounds for a disjoint rectangular cover."""
    remaining = np.asarray(solid, dtype=bool).copy()
    if remaining.ndim != 3:
        raise ValueError("solid voxel mask must be three dimensional")
    for lower in np.argwhere(remaining):
        if not remaining[tuple(lower)]:
            continue
        upper = lower + 1
        for axis in range(3):
            while upper[axis] < remaining.shape[axis]:
                slab = [slice(a, b) for a, b in zip(lower, upper)]
                slab[axis] = upper[axis]
                if not remaining[tuple(slab)].all():
                    break
                upper[axis] += 1
        remaining[tuple(slice(a, b) for a, b in zip(lower, upper))] = False
        yield tuple(map(int, lower)), tuple(map(int, upper))


def _xml_vector(vector) -> str:
    return " ".join(repr(float(value)) for value in vector)


def _add_rock(worldbody, name, lower, upper, resolution, *, visual=False):
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    attributes = {
        "name": name, "type": "box",
        "pos": _xml_vector((lo + hi) * (resolution / 2.0)),
        "size": _xml_vector((hi - lo) * (resolution / 2.0)),
    }
    if visual:
        shade = 0.025 * ((int(lo.sum()) + int(hi.sum())) % 4)
        attributes.update(
            group=str(_CUTAWAY_GROUP), contype="0", conaffinity="0",
            rgba=_xml_vector((0.22 + shade, 0.26 + shade, 0.32 + shade, 1.0)),
        )
    else:
        attributes.update(group=str(_COLLISION_GROUP), rgba="0.26 0.29 0.35 1")
    ET.SubElement(worldbody, "geom", attributes)


def _visual_cutaway(solid: np.ndarray) -> np.ndarray:
    exposed = np.zeros_like(solid)
    for axis in (0, 1):
        exposed |= np.roll(~solid, 1, axis=axis) | np.roll(~solid, -1, axis=axis)
    exposed &= solid
    exposed[:, :, :2] = solid[:, :, :2]
    exposed[:, :, 7:] = False
    return exposed


def _cave_mjcf(vehicle: ResolvedVehicle, world: CaveWorld, *, cutaway: bool = False) -> tuple[str, int]:
    root = ET.fromstring(vehicle_mjcf(vehicle, Track([])))
    worldbody = root.find("worldbody")
    quad = worldbody.find("body[@name='quad']")
    quad.set("pos", _xml_vector(world.start))
    worldbody.remove(worldbody.find("geom[@name='floor']"))
    worldbody.remove(worldbody.find("camera[@name='overview']"))
    boxes = list(merge_solid_voxels(world.solid))
    for index, (lower, upper) in enumerate(boxes):
        _add_rock(worldbody, f"rock_{index}", lower, upper, world.resolution)
    if cutaway:
        root.find("./visual/quality").set("shadowsize", "1024")
        root.find("./asset/texture[@type='skybox']").attrib.update(rgb1="0.035 0.055 0.09", rgb2="0.02 0.03 0.05")
        worldbody.find("light").set("castshadow", "false")
        for index, (lower, upper) in enumerate(merge_solid_voxels(_visual_cutaway(world.solid))):
            _add_rock(worldbody, f"cutaway_{index}", lower, upper, world.resolution, visual=True)
        ET.SubElement(worldbody, "camera", {
            "name": "overview", "pos": "7.35 -0.05 12.9", "xyaxes": "1 0 0 0 0.92 0.392", "fovy": "40",
        })
        for name, point, color in (
            ("entry_marker", world.start, "0.2 0.9 0.7 0.8"),
            ("goal_marker", world.goal if world.spec.task == "navigate" else world.target, "1 0.72 0.16 0.95"),
        ):
            ET.SubElement(worldbody, "site", {
                "name": name, "type": "sphere", "pos": _xml_vector(point), "size": "0.11", "rgba": color,
            })
    return ET.tostring(root, encoding="unicode"), len(boxes)


class _CaveVideo:
    """Render native poses and a visual-only cutaway of the collision world."""

    def __init__(self, mujoco, model, world, path: Path, fps: int, reference,original_route=None):
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw, ImageFont

        self.mujoco = mujoco
        self.image = Image
        self.draw = ImageDraw.Draw
        self.task = world.spec.task
        self.fps = fps
        self.frame_index = 0
        self.reference = reference
        self.original_route=reference.waypoints if original_route is None else original_route
        self.trail: list[np.ndarray] = []
        self.renderer = mujoco.Renderer(model, height=544, width=960)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[_COLLISION_GROUP] = 0
        self.options.geomgroup[_CUTAWAY_GROUP] = 1
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.writer = imageio.get_writer(
                self.path, fps=fps, codec="libx264", quality=8, macro_block_size=8,
            )
            self.display = ImageFont.load_default(size=27)
            self.body = ImageFont.load_default(size=16)
            self.small = ImageFont.load_default(size=13)
        except Exception:
            self.renderer.close()
            raise
        self.snapshot_written = False
        self.last_frame = None

    def _line(self, points, rgba, width):
        scene = self.renderer.scene
        color = np.asarray(rgba, dtype=np.float32)
        kind = self.mujoco.mjtGeom.mjGEOM_CAPSULE
        for source, destination in zip(points[:-1], points[1:]):
            if np.linalg.norm(destination-source)<1e-10:continue
            if scene.ngeom >= scene.maxgeom:
                break
            geom = scene.geoms[scene.ngeom]
            self.mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), color)
            self.mujoco.mjv_connector(geom, kind, width, source, destination)
            scene.ngeom += 1

    def _annotate(self, data, image):
        draw = self.draw(image)
        draw.rectangle((0, 0, 960, 81), fill="#0c1420")
        title = "Cave navigation" if self.task == "navigate" else "Cave inspection"
        draw.text((28, 13), title, font=self.display, fill="#f2f7fb")
        subtitle=("MuJoCo 4.0  |  C2 sensor-route execution  |  State feedback" if isinstance(self.reference,SmoothWaypointReference)
                  else "MuJoCo 4.0  |  Legacy stopped-waypoint execution  |  State feedback")
        draw.text((29, 51), subtitle,
                  font=self.body, fill="#acbbce")
        draw.text((424, 22), f"Native time  {data.time:05.1f} s", font=self.body, fill="#e8f4fd")
        draw.text((625, 22), f"Altitude  {float(data.qpos[2]):.2f} m", font=self.body, fill="#e8f4fd")
        progress = min(1.0, float(data.time) / self.reference.end_time_s)
        draw.rounded_rectangle((780, 27, 927, 35), radius=4, fill="#293b51")
        if progress > 0:
            draw.rounded_rectangle((780, 27, 780 + 147 * progress, 35), radius=4, fill="#54d9e3")
        draw.rectangle((0, 506, 960, 544), fill="#0c1420")
        for left, color, label in ((28, "#aebacc", "Original grid route"), (260, "#21dbe8", "Native flight")):
            draw.line((left, 526, left + 23, 526), fill=color, width=3)
            draw.text((left + 29, 517), label, font=self.body, fill="#ced8e8")
        draw.text((671, 517), "Visual cutaway · full rock geometry in physics",
                  font=self.small, fill="#9dafc5")

    def capture(self, data):
        if data.time + 1e-9 < self.frame_index / self.fps:
            return
        self.frame_index += 1
        self.trail.append(data.qpos[:3].copy())
        self.renderer.update_scene(data, camera="overview", scene_option=self.options)
        self._line(self.original_route, (0.82, 0.86, 0.94, 0.55), 0.019)
        self._line(self.trail[::4], (0.03, 0.92, 1.0, 1.0), 0.026)
        image = self.image.fromarray(self.renderer.render())
        self._annotate(data, image)
        self.writer.append_data(np.asarray(image))
        self.last_frame = image
        if not self.snapshot_written and data.time >= self.reference.end_time_s * 0.62:
            image.save(self.path.with_suffix(".png"))
            self.snapshot_written = True

    def close(self):
        try:
            self.writer.close()
            if not self.snapshot_written and self.last_frame is not None:
                self.last_frame.save(self.path.with_suffix(".png"))
        finally:
            self.renderer.close()


def _advance_physics(mujoco, model, data):
    mujoco.mj_step(model, data)
    # Implicitfast leaves contact geometry at the pre-integration pose.
    mujoco.mj_forward(model, data)


def _first_contact(model, data):
    drone_id = model.body("quad").id
    for contact in data.contact[:data.ncon]:
        first, second = map(int, contact.geom)
        if first >= 0 and second >= 0 and drone_id in (model.geom_bodyid[first], model.geom_bodyid[second]):
            return {
                "geom1": model.geom(first).name or f"unnamed_geom_{first}",
                "geom2": model.geom(second).name or f"unnamed_geom_{second}",
                "position_m": list(map(float, contact.pos)),
                "signed_distance_m": float(contact.dist),
            }
    return None


def verify_flight(artifact: CaveFlightArtifact, *, video_path: Path | None = None, fps: int = 20,
                  trajectory_mode: str = "smooth") -> CaveNativeOutcome:
    """Fly the saved estimated route using native dynamics and true state feedback."""
    if type(fps) is not int or not 1 <= fps <= 60:
        raise ValueError("video fps must be an integer in [1, 60]")
    if video_path is not None and sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    mujoco = ensure_runtime()
    from sim.codesign_sim.tracking_controller import TrackingController

    request = artifact.request
    vehicle = request.vehicle
    usable = vehicle.battery_energy_wh * (1.0 - request.mission.energy_reserve_fraction)
    extra_power = installed_power_w(vehicle.components.frame_id)
    world = CaveWorld.generate(artifact.spec)
    reference = create_reference(artifact,trajectory_mode)
    fidelity=SMOOTH_FIDELITY if trajectory_mode=="smooth" else NATIVE_FIDELITY
    reference_metrics={"source_waypoints":float(len(artifact.estimated_path)),"retained_waypoints":float(len(reference.waypoints))}
    if isinstance(reference,SmoothWaypointReference):
        reference_metrics.update(speed_bound_m_s=reference.speed_bound_m_s,
            acceleration_bound_m_s2=reference.acceleration_bound_m_s2,path_length_m=reference.path_length_m,
            required_stops=float(len(reference.stop_indices)),
            original_line_fallbacks=float(sum(not v for v in reference.clearance_verified)),
            yaw_rate_limit_rad_s=1.0,max_tracking_limit_m=SMOOTH_TRACKING_LIMIT_M)
    xml, boxes = _cave_mjcf(vehicle, world, cutaway=video_path is not None)
    source_id = identifier(request)
    try:
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        design = vehicle_to_design(vehicle)
        controller = TrackingController(model, design,**({"yaw_rate_limit":1.0} if trajectory_mode=="smooth" else {}))
        hover = vehicle.total_mass_kg * 9.81 / 4.0
        data.act[:] = min(hover, controller.fmax)
        data.ctrl[:] = data.act
        mujoco.mj_forward(model, data)
    except (mujoco.FatalError, ValueError) as exc:
        return CaveNativeOutcome(
            source_id, artifact.source_sha256, False, "SIMULATOR_ERROR", str(exc),
            0.0, reference.end_time_s, 0.0, usable, 0.0, 0.0, 0.0, 0.0, 0.0, None, [], boxes,
            fidelity=fidelity,reference_metrics=reference_metrics,
        )
    writer = _CaveVideo(mujoco, model, world, video_path, fps, reference,artifact.estimated_path[:,1:]) if video_path else None
    dt = float(model.opt.timestep)
    final = reference.waypoints[-1]
    finish_time = reference.end_time_s + SETTLE_S
    max_time = min(finish_time, request.mission.max_time_s)
    step_count = math.floor(max_time / dt + 1e-9)
    record_stride = max(1, round(0.05 / dt))
    trajectory = [(0.0, *map(float, data.qpos), *map(float, data.qvel[:3]))]
    energy = error_sum = error_max = 0.0
    sat_count = sample_count = 0
    last_valid = trajectory[0]
    failure_code = failure_message = None
    contact = _first_contact(model, data)
    warnings = tuple(getattr(mujoco.mjtWarning, name) for name in
                     ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC", "mjWARN_BADCTRL"))
    try:
        if writer:
            writer.capture(data)
        for step in range(1, step_count + 1):
            if contact is not None:
                break
            try:
                data.ctrl[:] = controller(data, reference(float(data.time)))
                _advance_physics(mujoco, model, data)
            except mujoco.FatalError as exc:
                failure_code, failure_message = "SIMULATOR_ERROR", str(exc)
                break
            if (
                any(data.warning[warning].number for warning in warnings)
                or not all(np.isfinite(state).all() for state in (data.qpos, data.qvel, data.act))
                or data.time <= last_valid[0]
            ):
                failure_code, failure_message = "INVALID_STATE", "Solver reported an invalid native state"
                break
            time_s = float(data.time)
            last_valid = (time_s, *map(float, data.qpos), *map(float, data.qvel[:3]))
            energy += (bench_power_w(vehicle, data.act) + extra_power) * dt / 3600.0
            error = float(np.linalg.norm(data.qpos[:3] - reference(time_s)[0]))
            error_sum += error**2
            error_max = max(error_max, error)
            sample_count += 1
            sat_count += int(np.any(data.ctrl >= 0.99 * controller.fmax))
            contact = _first_contact(model, data)
            if step % record_stride == 0 or contact is not None or energy > usable or step == step_count:
                trajectory.append(last_valid)
            if writer:
                writer.capture(data)
            if contact is not None or energy > usable:
                break
    finally:
        if writer:
            writer.close()
    last = last_valid
    if trajectory[-1][0] < last[0]:
        trajectory.append(last)
    error_m = float(np.linalg.norm(np.asarray(last[1:4]) - final))
    speed_m_s = float(np.linalg.norm(last[8:]))
    if failure_code is None:
        if contact is not None:
            failure_code, failure_message = "COLLISION", "Native drone geometry contacted cave rock"
        elif energy > usable:
            failure_code, failure_message = "ENERGY_LIMIT", "Estimated native flight exceeded usable battery energy"
        elif max_time < finish_time:
            failure_code, failure_message = "TIME_LIMIT", "Retimed path and settling exceeded the mission deadline"
        elif trajectory_mode=="smooth" and error_max>SMOOTH_TRACKING_LIMIT_M:
            failure_code, failure_message = "TRACKING_LIMIT", "Native midflight tracking error exceeded 0.05 m"
        elif error_m > FINAL_ERROR_M or speed_m_s > FINAL_SPEED_M_S:
            failure_code, failure_message = "TRACKING_LIMIT", "Native final position or settling speed missed tolerance"
    return CaveNativeOutcome(
        source_id, artifact.source_sha256, failure_code is None, failure_code, failure_message,
        last[0], reference.end_time_s, energy, usable, error_m, speed_m_s,
        math.sqrt(error_sum / max(1, sample_count)), error_max, sat_count / max(1, sample_count),
        contact, trajectory, boxes,fidelity=fidelity,reference_metrics=reference_metrics,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flight", type=Path, help="saved successful measured-map flight JSON")
    parser.add_argument("--check", action="store_true", help="check file and catalog identity without simulation")
    parser.add_argument("--verify", action="store_true", help="fly the saved route in MuJoCo (default)")
    parser.add_argument("--output", type=Path, help="write the verification result and native trajectory")
    parser.add_argument("--video", type=Path, help="also render a native cutaway MP4")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--trajectory",choices=("smooth","legacy"),default="smooth",
                        help="C2 corridor-checked execution (default) or the archived full-stop reference")
    args = parser.parse_args()
    if args.check and (args.verify or args.output or args.video):
        parser.error("--check cannot be combined with verification or rendering")
    try:
        artifact = load_artifact(args.flight)
        if args.check:
            print(json.dumps({
                "format": FLIGHT_FORMAT, "request_id": identifier(artifact.request),
                "input_sha256": artifact.source_sha256, "waypoints": len(artifact.estimated_path),
            }, indent=2))
            return 0
        if args.output and args.output.resolve() == args.flight.resolve():
            raise ValueError("native output path must differ from the source flight")
        if args.video and args.video.suffix.lower() != ".mp4":
            raise ValueError("video path must have an .mp4 extension")
        if args.video and args.output and args.output.resolve() in (
            args.video.resolve(), args.video.with_suffix(".png").resolve(),
        ):
            raise ValueError("native JSON, video and snapshot require distinct output paths")
        outcome = verify_flight(artifact, video_path=args.video, fps=args.fps,trajectory_mode=args.trajectory)
        payload = asdict(outcome)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        summary = {key: value for key, value in payload.items() if key != "trajectory"}
        print(json.dumps(summary, indent=2, allow_nan=False))
        return 0 if outcome.success else 1
    except (ValueError, TypeError, OSError, KeyError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
