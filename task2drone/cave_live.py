"""Native MuJoCo cave experiment with live sensing and continuous exploration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import math
import xml.etree.ElementTree as ET

import numpy as np

from .adapters.mujoco import ensure_runtime, vehicle_to_design
from .bench import bench_power_w
from .cave import decode_assembly, installed_power_w
from .cave_perception import sensor_directions
from .cave_replay import _advance_physics, _cave_mjcf, _first_contact, _xml_vector
from .cave_trajectory import SmoothWaypointReference, certified_free
from .cave_world import CaveWorld
from .sensors import compute_catalog, sensor_bundles, sensor_catalog

BACKEND = "cave-native-live-v2"
FIDELITY = "mujoco-4.0-native-rays-velocity-odometry-v2"
RESOLUTION = .40
SHAPE = (43, 34, 21)
TIMESTEP = .005
INSPECT_RANGE = 2.0


@dataclass(frozen=True)
class LiveSpec:
    layout: str = "shaft"
    illumination_lux: float = .01
    seed: int = 0
    max_time_s: float = 85.
    reflectivity: float = .65
    resolution_m: float = RESOLUTION
    task: str = "rescue"

    def __post_init__(self):
        if self.layout not in ("branch", "shaft") or self.task != "rescue":
            raise ValueError("expected a branch or shaft inspection")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("invalid cave seed")
        if self.resolution_m != RESOLUTION or not 5 <= self.max_time_s <= 240:
            raise ValueError("unsupported resolution or deadline")
        if not 0 <= self.illumination_lux <= 100 or not .05 <= self.reflectivity <= 1:
            raise ValueError("invalid optical conditions")

    @property
    def identity(self):
        return BACKEND + ":" + hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:24]


@dataclass(frozen=True)
class LiveBehavior:
    speed_m_s: float
    horizon_m: float
    kp: float

    def __post_init__(self):
        if not (0 < self.speed_m_s <= 2 and .6 <= self.horizon_m <= 3.5 and 2 <= self.kp <= 10):
            raise ValueError("invalid cave behavior")


BEHAVIORS = (LiveBehavior(1.05, 2.25, 5.0), LiveBehavior(1.55, 2.9, 7.0))


@lru_cache(maxsize=24)
def generate_cave(spec: LiveSpec):
    """Carve a measured-in-metres centreline into native collision voxels."""
    rng = np.random.default_rng(spec.seed)
    xyz = (np.moveaxis(np.indices(SHAPE), 0, -1) + .5) * RESOLUTION
    solid = np.ones(SHAPE, dtype=bool)
    start = np.array([2.15, 5.45, 5.75])
    if spec.layout == "shaft":
        trunk = np.array([start, [4.8, 6.15, 5.8], [6.6, 7.55, 5.55],
                          [8.55, 8.1, 3.4], [10.0, 8.55, 1.95],
                          [12.3, 8.2, 1.9], [14.1, 6.55, 2.1]])
    else:
        trunk = np.array([start, [4.8, 6.15, 5.75], [6.55, 7.5, 5.75],
                          [8.8, 7.25, 5.75], [10.8, 5.8, 5.75]])
    trunk[1:, :2] += rng.uniform(-.30, .30, (len(trunk) - 1, 2))
    target = trunk[-1].copy()

    def carve_segment(a, b, radius):
        offset = xyz - a
        direction = b - a
        fraction = np.clip(np.sum(offset * direction, axis=-1) / (direction @ direction), 0., 1.)
        distance = offset - fraction[..., None] * direction
        solid[np.sum(distance**2, axis=-1) <= radius**2] = False

    for i, (a, b) in enumerate(zip(trunk, trunk[1:])):
        carve_segment(a, b, (1.48 if i in (0, len(trunk)-2) else 1.32) + rng.uniform(-.07, .07))
    spur = np.array([trunk[1], [5.3, 3.55 + rng.uniform(-.4, .4), 5.55], [7.0, 2.55, 5.35]])
    for a, b in zip(spur, spur[1:]):
        carve_segment(a, b, 1.02)
    if spec.layout == "shaft":
        # Side pit is a dead end. The oblique main shaft connects two levels.
        carve_segment(trunk[4], np.array([10.2, 10.8, 1.22]), .94)
        carve_segment(trunk[5], np.array([12.55, 9.95, 2.8]), 1.00)
    solid[[0, -1], :, :] = True
    solid[:, [0, -1], :] = True
    solid[:, :, [0, -1]] = True
    solid.setflags(write=False)
    return CaveWorld(spec, solid, start, target, target)


@dataclass
class Observation:
    origin: np.ndarray
    directions: np.ndarray
    ranges: np.ndarray
    hits: np.ndarray
    valid: np.ndarray
    bearing: np.ndarray | None
    confirmed: bool
    sampled_at: float
    available_at: float


class ObservedVolume:
    """Occupancy derived from range readings. No truth geometry is accepted."""

    def __init__(self, shape=SHAPE, resolution=RESOLUTION):
        self.cells = np.full(shape, -1, dtype=np.int8)
        self.evidence = np.zeros(shape, dtype=np.int16)
        self.resolution = resolution

    def integrate(self, o, radius, planar):
        directions = o.directions[o.valid]
        ranges = o.ranges[o.valid]
        if not len(ranges):
            return
        r = self.resolution
        offsets = np.arange(0., max(ranges) + r/4, r/3)
        free = offsets[None, :] < (ranges - r*.55)[:, None]
        points = o.origin + directions[:, None, :] * offsets[None, :, None]
        indices = np.floor(points[free] / r).astype(int)
        if planar:
            slabs = math.ceil(radius/r)
            indices = np.concatenate([indices + (0, 0, dz) for dz in range(-slabs, slabs+1)])
        self._vote(indices, -2)
        hit = o.valid & o.hits
        ends = o.origin + o.directions[hit] * (o.ranges[hit, None] + r*.34)
        indices = np.floor(ends/r).astype(int)
        if planar and len(indices):
            indices = np.concatenate([indices + (0, 0, dz) for dz in range(-slabs, slabs+1)])
        self._vote(indices, 3)
        self.cells[:] = np.where(self.evidence < 0, 0, np.where(self.evidence > 1, 1, -1))

    def _vote(self, indices, value):
        inside = np.all((indices >= 0) & (indices < self.cells.shape), axis=1)
        indices = indices[inside]
        if len(indices):
            flat = np.unique(np.ravel_multi_index(indices.T, self.cells.shape))
            data = self.evidence.ravel()
            data[flat] = np.clip(data[flat] + value, -8, 14)

    def lookup(self, points):
        indices = np.floor(points / self.resolution).astype(int)
        valid = np.all((indices >= 0) & (indices < self.cells.shape), axis=-1)
        indices = np.clip(indices, 0, np.array(self.cells.shape)-1)
        return np.where(valid, self.cells[tuple(np.moveaxis(indices, -1, 0))], 1)

    def certifies(self, controls, radius):
        return certified_free(controls, self.cells, self.resolution, radius, max_depth=7)


class ContinuousExplorer:
    """Sample viewpoints in metres, screen with occupancy, and revisit known junctions."""

    def __init__(self, observed, entry, radius, *, planar, seed, horizon=2.25):
        self.map = observed
        self.entry = np.array(entry, dtype=float)
        self.radius = radius
        self.planar = planar
        self.horizon = horizon
        self.visited = [self.entry]
        self.home_index = None
        self.return_trail = [self.entry]
        self.rng = np.random.default_rng(seed)
        self.probes = np.array([[.55, 0, 0], [-.55, 0, 0], [0, .55, 0],
                                [0, -.55, 0], [0, 0, .55], [0, 0, -.55]])
        if planar:
            self.probes = self.probes[:4]

    def reached(self, waypoints, pose):
        points = [np.array(p) for p in waypoints[1:-1]] + [np.array(pose)]
        if self.home_index is not None:
            del self.return_trail[self.home_index+1:]
            self.home_index = None
        else:
            self.return_trail.extend(points)
        self.visited.extend(points)

    def _choices(self, origin, yaw, bias=None):
        angles = yaw + np.linspace(-np.pi, np.pi, 28, endpoint=False) + self.rng.uniform(-.065, .065)
        slopes = (0.,) if self.planar else (-1.05, -.67, -.37, -.15, 0., .22, .50, .90)
        azimuth, slope = np.meshgrid(angles, slopes)
        directions = np.column_stack((np.cos(azimuth.ravel()), np.sin(azimuth.ravel()), slope.ravel()))
        if bias is not None:
            direction = bias.copy()
            if self.planar:
                direction[2] = 0.
            if np.linalg.norm(direction) > 1e-8:
                directions = np.vstack((direction, directions))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        distances = np.array([self.horizon, .68*self.horizon, .42*self.horizon, .55])
        delta = (directions[:, None, :] * distances[None, :, None]).reshape(-1, 3)
        ends = origin + delta
        if self.planar:
            ends[:, 2] = self.entry[2]
        sample = origin + (ends-origin)[:, None, :] * np.linspace(0., 1., 11)[None, :, None]
        clear = np.all(self.map.lookup(sample) == 0, axis=1)
        return ends[clear]

    def _select(self, origin, yaw, bias=None, initial=False):
        ends = self._choices(origin, yaw, bias)
        if not len(ends):
            return None
        delta = ends-origin
        distance = np.linalg.norm(delta, axis=1)
        history = np.array(self.visited[:-1] if len(self.visited)>1 else self.visited)
        novelty = np.min(np.linalg.norm(ends[:, None, :] - history, axis=-1), axis=1)
        unknown = np.mean(self.map.lookup(ends[:, None, :] + self.probes) == -1, axis=1)
        away = np.linalg.norm(ends-self.entry, axis=1) - np.linalg.norm(origin-self.entry)
        score = .45*distance + 1.3*np.minimum(2., novelty) + .50*unknown + .38*away
        score += .18*(delta[:, 0]*np.cos(yaw)+delta[:, 1]*np.sin(yaw))
        if bias is None:
            score -= .55*np.abs(delta[:, 2]) + .22*delta[:, 2]
        if bias is not None:
            score += 3.4*(delta @ bias)/np.maximum(distance, .01) + .72*(delta @ bias)
        if not initial:
            score[novelty < .53] -= 3.5
        safe_origin = self.map.certifies(np.array([origin, origin]), self.radius)
        if not safe_origin:
            return None
        for i in np.argsort(-score, kind="stable")[:100]:
            if score[i] < .14 or (not initial and novelty[i] < .30):
                continue
            if (self.map.certifies(np.array([ends[i], ends[i]]), self.radius+.065)
                    and self.map.certifies(np.array([origin, ends[i]]), self.radius)):
                return ends[i]
        return None

    def explore(self, pose, yaw, bearing=None):
        end = self._select(pose, yaw, bearing, initial=len(self.visited)==1)
        if end is None:
            return None
        delta = end-pose
        # The intermediate viewpoint is the result of the measured search,
        # and a second continuous sample allows the reference to carry velocity.
        trial = self._select(end, math.atan2(delta[1], delta[0]), bearing, initial=True)
        if trial is not None and np.dot(trial-end, delta) > 0 and np.linalg.norm(trial-pose) < 1.65*self.horizon:
            return np.array([pose, end, trial])
        return np.array([pose, end])

    def home(self, pose, yaw=0., *, repair=False):
        if len(self.return_trail) <= 1:
            return None
        for i, point in enumerate(self.return_trail[:-1]):
            if .08 < np.linalg.norm(point-pose) <= 5.2 and self.map.certifies(np.array([pose, point]), self.radius):
                self.home_index = i
                return np.array([pose, point])
        if repair:
            # Find a measured-free bridge back to an earlier breadcrumb.
            target = min(self.return_trail[:-1], key=lambda p: np.linalg.norm(p-pose))
            bias = target-pose
            if np.linalg.norm(bias) > .08:
                bridge = self._select(pose, yaw, bias/np.linalg.norm(bias), initial=True)
                if bridge is not None and np.linalg.norm(bridge-target) < np.linalg.norm(bias)-.08:
                    self.home_index = len(self.return_trail)-1
                    return np.array([pose, bridge])
        return None


def native_xml(vehicle, world):
    xml, _ = _cave_mjcf(vehicle, world)
    root = ET.fromstring(xml)
    body = root.find("./worldbody/body[@name='quad']")
    ET.SubElement(body, "site", name="onboard", pos="0 0 0", size=".001")
    ET.SubElement(body, "camera", name="cave_fpv", pos=".12 0 .025", xyaxes="0 -1 0 0 0 1", fovy="67")
    ET.SubElement(root.find("worldbody"), "geom", name="inspection_marker", type="sphere",
                  pos=_xml_vector(world.target), size=".15", contype="0", conaffinity="0",
                  group="5", rgba=".95 .43 .05 1")
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "velocimeter", name="onboard_velocity", site="onboard")
    ET.SubElement(sensor, "framequat", name="onboard_attitude", objtype="site", objname="onboard")
    ET.SubElement(sensor, "gyro", name="onboard_rates", site="onboard")
    return ET.tostring(root, encoding="unicode")


class NativeSensors:
    def __init__(self, mujoco, model, world, bundle, compute, seed):
        self.mj, self.model, self.world = mujoco, model, world
        self.rays, self.recognition = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
        self.body = model.body("quad").id
        self.groups = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
        sensors = [sensor_catalog()[sid] for sid in sensor_bundles()[bundle].sensor_ids]
        self.range_sensor = next(s for s in sensors if s.metric_depth)
        self.thermal = any(s.kind == "thermal" for s in sensors)
        self.planar = self.range_sensor.kind == "lidar_2d"
        self.compute = compute_catalog()[compute]
        sp = self.range_sensor
        # Elevation sampling approximation for the reduced 3D lidar stream;
        # depth camera rays have a fixed down-tilted mount.
        centre = {"lidar_2d": 0., "lidar_3d": -10., "depth": -16.}[sp.kind]
        self.beams = sensor_directions(sp.kind, sp.fov_horizontal_deg, sp.fov_vertical_deg,
                                       sp.points_per_frame, 0., centre)
        compute_points = len(self.beams) + (192 if self.thermal else 64)
        self.delay = self.compute.base_latency_s + compute_points/self.compute.points_per_second
        self.period = max(1./sp.rate_hz, 1./8.6 if self.thermal else 0.) + self.delay + .08
        self.marker = model.geom("inspection_marker").id

    def capture(self, data, estimated, rotation):
        sp = self.range_sensor
        origin = data.site("onboard").xpos
        physical_rotation = data.site("onboard").xmat.reshape(3, 3)
        if self.planar:
            # Tilt-compensated planar mapping at the entry flight level.
            yaw = math.atan2(physical_rotation[1, 0], physical_rotation[0, 0])
            c, s = math.cos(yaw), math.sin(yaw)
            physical_rotation = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
            yaw = math.atan2(rotation[1, 0], rotation[0, 0])
            c, s = math.cos(yaw), math.sin(yaw)
            rotation = np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        physical = np.ascontiguousarray(self.beams @ physical_rotation.T)
        directions = self.beams @ rotation.T
        maximum = min(7.0, sp.range_m)
        distances = np.empty(len(physical))
        ids = np.empty(len(physical), dtype=np.int32)
        self.mj.mj_multiRay(self.model, data, origin, physical.ravel(), self.groups, True,
                           self.body, ids, distances, None, len(physical), maximum)
        hits = (ids >= 0) & (distances >= 0.) & (distances <= maximum)
        raw = np.where(hits, distances, maximum)
        dropout = .008 + .10*(1.-self.world.spec.reflectivity)
        valid = (raw >= sp.min_range_m) & (self.rays.random(len(raw)) >= dropout)
        ranges = np.clip(raw + self.rays.normal(0., sp.range_noise_m, len(raw)), sp.min_range_m, maximum)
        bearing, confirmed = self._observe_marker(data, rotation)
        return Observation(estimated.copy(), directions, ranges, hits, valid, bearing, confirmed,
                           float(data.time), float(data.time)+self.delay)

    def _observe_marker(self, data, estimated_rotation):
        if not self.thermal and self.world.spec.illumination_lux < 1.:
            return None, False
        origin = data.site("onboard").xpos
        delta = data.geom_xpos[self.marker]-origin
        distance = np.linalg.norm(delta)
        if not 1e-8 < distance < (6.0 if self.thermal else 4.5):
            return None, False
        basis = data.site("onboard").xmat.reshape(3, 3)
        local = basis.T @ (delta/distance)
        if (local[0] <= 0 or abs(math.atan2(local[1], local[0])) > .50
                or abs(math.atan2(local[2], np.hypot(*local[:2]))) > .43):
            return None, False
        wall = self.mj.mj_ray(self.model, data, origin, np.ascontiguousarray(delta/distance),
                              self.groups, True, self.body, None)
        if 0 <= wall < distance-.14:
            return None, False
        noisy = estimated_rotation @ (local + self.recognition.normal(0., .012, 3))
        # An angular footprint test is represented by this range threshold
        # inside the simulated imager. Metric target depth is never exported.
        return noisy/np.linalg.norm(noisy), bool(distance < INSPECT_RANGE)


def score_stopped_return(actual_position, actual_velocity, entry):
    """Apply the terminal truth tolerance only after the onboard policy stops."""
    return np.linalg.norm(actual_position-entry)<.36 and np.linalg.norm(actual_velocity)<.20


def fly(vehicle, spec, behavior, seed, *, record=False):
    """Run one native mission. Truth enters acquisition and scoring only."""
    mj = ensure_runtime()
    from sim.codesign_sim.tracking_controller import TrackingController

    world = generate_cave(spec)
    model = mj.MjModel.from_xml_string(native_xml(vehicle, world))
    model.opt.timestep = TIMESTEP
    data = mj.MjData(model)
    controller = TrackingController(model, vehicle_to_design(vehicle), kp=behavior.kp,
                                    kd=2*math.sqrt(behavior.kp)*.83, yaw_rate_limit=1.25)
    data.act[:] = vehicle.total_mass_kg*9.81/4
    data.ctrl[:] = data.act
    mj.mj_forward(model, data)
    _, bundle, tier = decode_assembly(vehicle.components.frame_id)
    sensors = NativeSensors(mj, model, world, bundle, tier, seed)
    volume = ObservedVolume()
    radius = vehicle.arm_length_m+vehicle.propeller_diameter_m/2+.045
    planner = ContinuousExplorer(volume, world.start, radius, planar=sensors.planar,
                                 seed=seed, horizon=behavior.horizon_m)
    estimate = planner.entry.copy()
    bias_rng = np.random.default_rng(np.random.SeedSequence([seed, 615]))
    velocity_bias = bias_rng.uniform(-.0007, .0007, 3)
    rotation_flat = np.empty(9)
    zero = np.zeros(3)
    pending = reference = None
    reference_t = next_scan = next_plan = 0.
    yaw_command = 0.
    hold = estimate.copy()
    bearing = None
    bearing_time = -100.
    returning = stopped_at_entry = finished = False
    energy = distance = max_error = max_depth = 0.
    previous = data.qpos[:3].copy()
    failures = "TIME_LIMIT"
    scans = points = plans = diagonal = certified_curves = 0
    sensor_wait = 0.
    last_movement = 0.
    history, planned, events, observations = [], [], [], []
    observed_start_unknown = int(np.count_nonzero(volume.cells == -1))
    installed = installed_power_w(vehicle.components.frame_id)
    usable = vehicle.battery_energy_wh * .85
    contact = _first_contact(model, data)
    requested = (hold, zero, zero)
    for step in range(round(spec.max_time_s/TIMESTEP)):
        t = float(data.time)
        if contact is not None:
            failures = "COLLISION"
            break
        mj.mju_quat2Mat(rotation_flat, data.sensor("onboard_attitude").data)
        rotation = rotation_flat.reshape(3, 3)
        velocity = rotation @ data.sensor("onboard_velocity").data + velocity_bias
        if step:
            estimate += velocity*TIMESTEP
        if pending is not None and t >= pending.available_at:
            volume.integrate(pending, radius, sensors.planar)
            scans += 1
            points += int(np.count_nonzero(pending.valid))
            sensor_wait += pending.available_at-pending.sampled_at
            if pending.bearing is not None and not returning:
                bearing = pending.bearing
                bearing_time = t
                if pending.confirmed:
                    returning = True
                    events.append({"time_s": t, "phase": "confirmed_target",
                                   "position_m": estimate.tolist()})
            if record:
                observations.append({"time_s": t, "capture_time_s": pending.sampled_at,
                                     "origin": pending.origin.tolist(), "rays": pending.directions.tolist(),
                                     "ranges_m": pending.ranges.tolist(), "valid": pending.valid.tolist(),
                                     "hit": pending.hits.tolist(), "bearing": None if pending.bearing is None else pending.bearing.tolist(),
                                     "confirmed": bool(pending.confirmed)})
            pending = None
        if pending is None and t >= next_scan:
            pending = sensors.capture(data, estimate, rotation)
            next_scan = t+sensors.period

        # Finish the currently certified leg at a settled continuous viewpoint.
        # New observations accumulate throughout the leg and guide the next one.
        if reference is not None and t-reference_t >= reference.end_time_s+.10:
            planner.reached(reference.waypoints, estimate)
            reference = None
            hold = estimate.copy()
            last_movement = t
            next_plan = t+.35
        if (returning and reference is None and np.linalg.norm(estimate-planner.entry)<.28
                and np.linalg.norm(velocity)<.20):
            stopped_at_entry = True
            break
        if reference is None and t >= next_plan:
            yaw = math.atan2(rotation[1, 0], rotation[0, 0])
            target = bearing if t-bearing_time < 5.0 else None
            route = planner.home(estimate, yaw, repair=True) if returning else planner.explore(estimate, yaw, target)
            if route is None and not returning and t-last_movement > 4.5 and len(planner.visited)>2:
                route = planner.home(estimate)
            next_plan = t+.38
            if route is not None:
                candidate = SmoothWaypointReference(route, cells=volume.cells, resolution=RESOLUTION,
                    radius=radius, max_speed=behavior.speed_m_s, max_acceleration=1.55, simplification_tolerance=.16)
                if not all(candidate.clearance_verified):
                    planner.home_index = None
                if all(candidate.clearance_verified):
                    reference, reference_t = candidate, t
                    plans += 1
                    diagonal += sum(np.count_nonzero(np.abs(v)>.04)>1 for v in np.diff(candidate.waypoints,axis=0))
                    certified_curves += len(candidate.controls)
                    if record:
                        planned.append({"time_s":t, "duration_s":candidate.end_time_s,
                                       "controls":np.asarray(candidate.controls).tolist(), "knots_s": candidate.times_s.tolist(),
                                       "returning":returning})
        if reference is None:
            requested = (hold, zero, zero)
            yaw_command += .93*TIMESTEP
        else:
            requested = reference(t-reference_t)
            tangent = requested[1][:2]
            if np.linalg.norm(tangent)>.08:
                yaw_command = math.atan2(tangent[1], tangent[0])
        thrust, rates = controller.position_controller(estimate, velocity, rotation, requested, heading_rad=yaw_command)
        data.ctrl[:] = controller.rate_controller(thrust, rates, data.sensor("onboard_rates").data)
        max_error = max(max_error, float(np.linalg.norm(requested[0]-estimate)))
        if record and step%20==0:
            history.append([t, *data.qpos.tolist(), *estimate.tolist(), *requested[0].tolist(), energy])
        try:
            _advance_physics(mj, model, data)
        except mj.FatalError:
            failures = "SIMULATOR_ERROR"
            break
        if not (data.time > t and np.isfinite(data.qpos).all()
                and np.isfinite(data.qvel).all() and np.isfinite(data.act).all()):
            failures = "INVALID_STATE"
            break
        contact = _first_contact(model, data)
        distance += float(np.linalg.norm(data.qpos[:3]-previous))
        previous[:] = data.qpos[:3]
        max_depth = max(max_depth, float(world.start[2]-data.qpos[2]))
        energy += (bench_power_w(vehicle, data.act)+installed)*TIMESTEP/3600.
        if reference is None and t-last_movement > 9.2:
            failures = "RETURN_BLOCKED" if returning else "NO_REACHABLE_FRONTIER"
            break
        if energy > usable:
            failures = "ENERGY_LIMIT"
            break
    if stopped_at_entry:
        finished = bool(score_stopped_return(data.qpos[:3],data.qvel[:3],world.start))
        failures = None if finished else "RETURN_POSE_MISS"
        events.append({"time_s":float(data.time),"phase":"returned_to_entry" if finished else "estimated_arrival_miss",
                       "position_m":estimate.tolist()})
    if contact is not None:
        failures = "COLLISION"
        finished = False
    if failures == "TIME_LIMIT":
        failures = "RETURN_TIMEOUT" if returning else "TARGET_NOT_CONFIRMED"
    invalid = failures in ("INVALID_STATE", "SIMULATOR_ERROR")
    outcome = {"success":finished, "failure_code":failures, "time_s":t if invalid else float(data.time),
               "energy_wh":energy,"distance_m":distance,"depth_m":max_depth, "contact":contact,
               "target_confirmed":returning, "scans":scans, "range_points":points, "plans":plans,
               "diagonal_segments":int(diagonal), "certified_segments":certified_curves,
               "observed_cells":int(np.count_nonzero(volume.cells!=-1)), "initial_unknown_cells":observed_start_unknown,
               "mean_compute_latency_s":sensor_wait/max(1,scans), "max_estimated_tracking_error_m":max_error,
               "odometry_error_m":None if invalid else float(np.linalg.norm(data.qpos[:3]-estimate)),
               "events":events}
    if record:
        if not invalid:
            history.append([float(data.time), *data.qpos.tolist(), *estimate.tolist(), *requested[0].tolist(), energy])
        outcome.update(trajectory=history, planned=planned, observations=observations, map_cells=volume.cells.tolist())
    return outcome
