"""Sensor-dependent cave evaluator behind the unchanged outer-loop contract.

Search fidelity: stopped-waypoint, acceleration-limited point mass; not MuJoCo.
Range processing and online planning operate on measured occupancy only.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from functools import lru_cache
import json
import math
import numpy as np

from .bench import bench_catalog, bench_power_w
from .catalog import Frame, SyntheticCatalog
from .cave_world import CaveSpec, CaveWorld
from .cave_perception import MeasuredMap, ray_scan, integrate_scan, sensor_directions, plan_path, inflated_obstacles
from .models import EvaluationRequest, EvaluationResult, Metrics, MissionSpec
from .provenance import provenance
from .feasibility import screen
from .sensors import sensor_catalog, sensor_bundles, compute_catalog, catalog_hash

BACKEND = "cave-measured-map-v2"
FIDELITY = "raycast-occupancy-acceleration-limited-v2"


def decode_assembly(identifier):
    values=identifier.split("~")
    if len(values)!=3 or values[0] not in bench_catalog().frames or values[1] not in sensor_bundles() or values[2] not in compute_catalog():
        raise ValueError("unknown frame/sensor/compute assembly")
    return tuple(values)


@lru_cache(maxsize=1)
def cave_catalog():
    base=bench_catalog()
    frames={}
    for f,frame in base.frames.items():
        for b,bundle in sensor_bundles().items():
            for c,compute in compute_catalog().items():
                frames[f"{f}~{b}~{c}"]=Frame(frame.mass_kg+bundle.mass_kg+compute.mass_kg,
                    frame.cost_usd+bundle.cost_usd+compute.cost_usd, frame.arm_length_m)
    return replace(base,frames=frames,catalog_id="cave-assemblies-v1:"+catalog_hash())


def installed_power_w(frame_id):
    _,b,c=decode_assembly(frame_id)
    return sensor_bundles()[b].power_w+compute_catalog()[c].power_w


def cave_mission(spec, *, budget_usd=1400., max_mass_kg=2.):
    return MissionSpec("cave_"+spec.task,spec.identity,path_length_m=30.,payload_mass_kg=0.,
                       max_cost_usd=budget_usd,max_mass_kg=max_mass_kg,min_thrust_to_weight=1.5,
                       energy_reserve_fraction=.15,max_time_s=spec.max_time_s)


def cave_settings(spec):
    return {"cave_spec":json.dumps(asdict(spec),sort_keys=True),"sensor_catalog_sha256":catalog_hash(),
            "behavior_protocol":"stopped-waypoint-2speeds-shared-panorama-v2"}


def acquire(world, measured, true_origin, estimated_origin, bundle_id, compute_id, yaw,
            strategy, rng, radius):
    """Acquisition boundary: only this function sees world geometry/target.

    Planner receives occupied/free voxels and optional noisy bearing; target
    distance/coordinates are never returned. MID-360 is modeled in its native
    fixed horizontal mounting with elevation -7 to +52 degrees.
    """
    bundle=sensor_bundles()[bundle_id]; compute=compute_catalog()[compute_id]
    latency=0.; points=0; thermal=False; has_3d=False; panoramic_rotation=False
    for sid in bundle.sensor_ids:
        sensor=sensor_catalog()[sid]
        if not sensor.metric_depth:
            thermal=True; continue
        has_3d |= sensor.kind != "lidar_2d"
        headings=[yaw]
        if sensor.fov_horizontal_deg<359 and strategy=="panorama":
            # Eight 45-degree headings cover depth FOV without angular gaps.
            headings=[yaw+k*math.pi/4 for k in range(8)]
        for heading in headings:
            directions=sensor_directions(sensor.kind,sensor.fov_horizontal_deg,sensor.fov_vertical_deg,
                                         sensor.points_per_frame,round(heading,6),sensor.vertical_center_deg)
            # Local cave extent caps useful range, never the part's catalog range.
            maximum=min(sensor.range_m,9.)
            dropout=max(0.,(.20-world.spec.reflectivity))*.6
            scan=ray_scan(world,true_origin,directions,maximum,sensor.min_range_m,
                          sensor.range_noise_m,rng,dropout=dropout)
            integrate_scan(measured,estimated_origin,scan,
                           planar_extrusion_m=radius if sensor.kind=="lidar_2d" else 0.)
            points+=int(np.count_nonzero(scan.valid))
            latency+=1/sensor.rate_hz+compute.base_latency_s+len(directions)/compute.points_per_second
        if len(headings)>1:
            panoramic_rotation=True
    # Idealized RGB recognition from the fixed avionics camera; no RGB depth.
    delta=world.target-true_origin; distance=float(np.linalg.norm(delta))
    horizontal=abs(math.atan2(math.sin(math.atan2(delta[1],delta[0])-yaw),math.cos(math.atan2(delta[1],delta[0])-yaw)))
    elevation=abs(math.atan2(delta[2],np.linalg.norm(delta[:2])))
    fov_ok=(strategy=="panorama" or horizontal<math.radians(28.5)) and elevation<math.radians(22.)
    target_detected=bool(distance<(6. if thermal else 4.) and fov_ok and
                         (thermal or world.spec.illumination_lux>=1.) and world.line_of_sight(true_origin,world.target))
    bearing=None
    if target_detected:
        bearing=delta/max(distance,1e-9)+rng.normal(0,.012,3)
        bearing=(bearing/np.linalg.norm(bearing)).tolist()
    if world.spec.task=="rescue":
        frames=8 if strategy=="panorama" else 1
        if thermal:
            imager=sensor_catalog()["lepton35"]
            frame_time=1/imager.rate_hz+compute.base_latency_s+imager.points_per_frame/compute.points_per_second
        else:
            # Fixed-avionics RGB recognition surrogate, same angular window;
            # no RGB metric depth. Installed 8 W avionics includes this camera.
            frame_time=1/30.+compute.base_latency_s+192/compute.points_per_second
        latency+=frames*frame_time
        panoramic_rotation |= frames>1
    if panoramic_rotation:
        latency+=2*math.pi/1.8  # one shared physical sweep for co-mounted sensors
    # Idealized recognition of a 0.30 m warm/visible target. A sufficient image
    # angular diameter is a confirmation signal; no metric range is exported.
    confirmed=target_detected and 2*math.atan2(.15,max(distance,1e-9))>2*math.atan2(.15,2.)
    return {"latency_s":latency,"range_points":points,"target_detected":target_detected,
            "target_confirmed":bool(confirmed),
            "target_bearing":bearing,"three_dimensional":bool(has_3d)}


@dataclass(frozen=True)
class CaveBehavior:
    cruise_m_s: float = .8
    scan_strategy: str = "forward"
    clearance_m: float = .025

    def __post_init__(self):
        if self.cruise_m_s not in (.8,1.3) or self.scan_strategy not in ("forward","panorama") or self.clearance_m != .025:
            raise ValueError("behavior outside pinned protocol")


def _frontier(measured, start, visited, planar):
    free=measured.cells==0
    adjacent=np.zeros_like(free)
    for axis in range(2 if planar else 3):
        for shift in (-1,1): adjacent |= np.roll(measured.cells==-1,shift,axis=axis)
    candidates=np.argwhere(free&adjacent)
    if planar: candidates=candidates[candidates[:,2]==start[2]]
    candidates=[tuple(map(int,p)) for p in candidates if tuple(p) not in visited and np.linalg.norm(p-start)>1.5]
    # Exploration prior: progress away from the known entry; no target location.
    return max(candidates,key=lambda p:(p[0]+.15*abs(p[1]-start[1]),p),default=None)


def run_cave(vehicle, spec, behavior, seed=0, *, record=False):
    world=CaveWorld.generate(spec)
    measured=MeasuredMap(world.shape,world.resolution)
    _,bundle,compute=decode_assembly(vehicle.components.frame_id)
    rng=np.random.default_rng(seed)
    p=world.start.copy(); estimated=p.copy(); entry=estimated.copy()
    radius=vehicle.arm_length_m+vehicle.propeller_diameter_m/2
    planning_radius=radius+behavior.clearance_m
    power_extra=installed_power_w(vehicle.components.frame_id)
    hover=bench_power_w(vehicle,[vehicle.total_mass_kg*9.81/4]*4)+power_extra
    acceleration=min(4.,max(.5,.08*math.sqrt(max(0,(vehicle.total_max_thrust_n/vehicle.total_mass_kg)**2-9.81**2))))
    t=energy=distance=0.; scans=range_points=0; yaw=0.; returning=False; found=False
    trajectory=[(0.,*p)]; estimates=[(0.,*estimated)]; events=[]; visited=set(); failure="TIME_LIMIT"
    stuck=0; target_bearing=None; bearing_observations=[]; target_estimate=None
    for step in range(180):
        observation=acquire(world,measured,p,estimated,bundle,compute,yaw,behavior.scan_strategy,rng,planning_radius)
        scans+=1; range_points+=observation["range_points"]
        t+=observation["latency_s"]; energy+=hover*observation["latency_s"]/3600
        if observation["target_detected"]:
            target_bearing=np.asarray(observation["target_bearing"])
            bearing_observations.append((estimated.copy(),target_bearing.copy()))
            if len(bearing_observations)>1:
                # Multi-view bearing triangulation, no thermal range oracle.
                recent=bearing_observations[-20:]
                projectors=[np.eye(3)-np.outer(d,d) for _,d in recent]
                matrix=sum(projectors)
                if np.linalg.cond(matrix)<1e4 and np.linalg.norm(recent[-1][0]-recent[0][0])>.4:
                    estimate=np.linalg.solve(matrix,sum(a@o for a,(o,_) in zip(projectors,recent)))
                    residual=np.mean([np.linalg.norm(a@(estimate-o)) for a,(o,_) in zip(projectors,recent)])
                    if residual<.3: target_estimate=estimate
            if not found and observation["target_confirmed"]:
                found=True; returning=True; events.append({"time_s":t,"phase":"target_confirmed_return"})
        if t>spec.max_time_s: break
        if energy>vehicle.battery_energy_wh*.85: failure="ENERGY_LIMIT"; break
        start=measured.index(estimated)
        if any(i<1 or i>=n-1 for i,n in zip(start,world.shape)): failure="LOCALIZATION_BOUNDS"; break
        measured.cells[start]=0
        planar=not observation["three_dimensional"]
        if spec.task=="navigate":
            goal=measured.index(world.goal)  # mission survey waypoint, not geometry
            if np.linalg.norm(estimated-world.goal)<.4:
                failure=None if np.linalg.norm(p-world.goal)<.5 else "LOCALIZATION_GOAL_ERROR"
                events.append({"time_s":t,"phase":"goal_reached"}); break
        elif returning:
            goal=measured.index(entry)
            if np.linalg.norm(estimated-entry)<.4:
                failure=None if np.linalg.norm(p-world.start)<.5 else "LOCALIZATION_GOAL_ERROR"
                events.append({"time_s":t,"phase":"entry_returned"}); break
        elif target_estimate is not None:
            goal=tuple(np.clip(np.floor(target_estimate/world.resolution).astype(int),1,np.asarray(world.shape)-2))
            if planar: goal=(goal[0],goal[1],start[2])
        elif target_bearing is not None:
            # Bearing-only steering selects an observed free vantage, never
            # fabricates a thermal range or uses the true target coordinates.
            candidates=np.argwhere(measured.cells==0)
            delta=(candidates+.5)*world.resolution-estimated
            dist=np.linalg.norm(delta,axis=1)
            projection=delta@target_bearing
            ok=(dist>.45)&(dist<2.)&(projection>dist*.75)
            if planar: ok &= candidates[:,2]==start[2]
            ok &= np.array([tuple(p) not in visited for p in candidates])
            visible=candidates[ok]
            goal=tuple(map(int,visible[np.argmax(projection[ok])])) if len(visible) else _frontier(measured,np.asarray(start),visited,planar)
            if goal is None: target_bearing=None; continue
        else:
            goal=_frontier(measured,np.asarray(start),visited,planar)
            if goal is None:
                stuck+=1; yaw+=math.pi/3; t+=math.pi/3/1.8; energy+=hover*(math.pi/3/1.8)/3600
                if stuck>8: failure="NO_FRONTIER"; break
                continue
        path=plan_path(measured,start,goal,radius_m=planning_radius,planar=planar)
        if not path or len(path)<2:
            visited.add(goal); stuck+=1; target_bearing=None; target_estimate=None
            if stuck>8: failure="NO_OBSERVED_ROUTE"; break
            yaw+=math.pi/3; t+=math.pi/3/1.8; energy+=hover*(math.pi/3/1.8)/3600; continue
        next_cell=path[1]
        if measured.cells[next_cell]!=0:
            stuck+=1; visited.add(goal)
            new_yaw=math.atan2(next_cell[1]-start[1],next_cell[0]-start[0])
            turn=abs(math.atan2(math.sin(new_yaw-yaw),math.cos(new_yaw-yaw)))/1.8
            t+=turn; energy+=hover*turn/3600; yaw=new_yaw
            if stuck>8: failure="UNOBSERVED_SPACE"; break
            continue
        stuck=0; visited.add(start)
        destination=measured.center(next_cell)
        delta=destination-estimated
        new_yaw=math.atan2(delta[1],delta[0]) if np.linalg.norm(delta[:2])>.01 else yaw
        turn=abs(math.atan2(math.sin(new_yaw-yaw),math.cos(new_yaw-yaw)))/1.8
        t+=turn; energy+=hover*turn/3600; yaw=new_yaw
        length=float(np.linalg.norm(delta))
        accel_time=min(behavior.cruise_m_s/acceleration,math.sqrt(length/acceleration))
        peak_speed=acceleration*accel_time
        cruise_time=max(0.,(length-acceleration*accel_time**2)/peak_speed)
        move_time=2*accel_time+cruise_time
        # Symmetric rest-to-rest acceleration profile, sampled for collisions.
        steps=max(2,math.ceil(move_time/.04)); old=p.copy(); est_old=estimated.copy()
        vertical=abs(delta[2])/max(length,1e-9)*acceleration
        thrust=vehicle.total_mass_kg*math.sqrt((9.81+vertical)**2+acceleration**2-vertical**2)
        move_power=bench_power_w(vehicle,[min(thrust,vehicle.total_max_thrust_n)/4]*4)+power_extra
        collided=False
        for k in range(1,steps+1):
            tau=k/steps*move_time
            traveled=(.5*acceleration*tau**2 if tau<accel_time else
                      length-.5*acceleration*(move_time-tau)**2 if tau>move_time-accel_time else
                      .5*acceleration*accel_time**2+peak_speed*(tau-accel_time))
            fraction=traveled/max(length,1e-9)
            p=old+delta*fraction
            t+=move_time/steps; energy+=move_power*move_time/steps/3600
            if record and (k==steps or k%4==0): trajectory.append((float(t),*map(float,p)))
            if world.collides(p,radius): collided=True; break
        estimated=est_old+(p-old)+rng.normal(0,spec.odometry_noise_m*math.sqrt(max(length,.01)),3)
        distance+=float(np.linalg.norm(p-old))
        if record: estimates.append((float(t),*map(float,estimated)))
        if collided: failure="COLLISION"; break
        if t>spec.max_time_s: failure="TIME_LIMIT"; break
        if energy>vehicle.battery_energy_wh*.85: failure="ENERGY_LIMIT"; break
    else:
        failure="PLANNING_STEP_LIMIT"
    success=failure is None
    outcome={"success":success,"failure_code":failure,"time_s":float(t),"energy_wh":float(energy),
             "distance_m":distance,"scans":scans,"range_points":range_points,"target_found":found,
             "observed_voxels":int(np.count_nonzero(measured.cells!=-1)),"behavior":asdict(behavior),
             "events":events,"installed_sensing_compute_power_w":power_extra,
             "acceleration_limit_m_s2":acceleration}
    if record:
        outcome.update(trajectory=trajectory,estimated_trajectory=estimates,map_cells=measured.cells.tolist())
    return outcome


class CaveTaskEvaluator:
    def __init__(self): self.rollouts=0

    def evaluate(self,request: EvaluationRequest):
        if request.backend!=BACKEND or request.fidelity!=FIDELITY:
            raise ValueError("wrong cave backend/fidelity")
        if set(request.inner_loop_settings)!=set(cave_settings(CaveSpec())):
            raise ValueError("unexpected cave settings")
        spec=CaveSpec(**json.loads(request.inner_loop_settings["cave_spec"]))
        if request.inner_loop_settings!=cave_settings(spec) or request.mission.environment_id!=spec.identity or request.mission.task_id!="cave_"+spec.task:
            raise ValueError("cave mission/settings/catalog identity mismatch")
        if request.mission!=cave_mission(spec,budget_usd=request.mission.max_cost_usd,max_mass_kg=request.mission.max_mass_kg):
            raise ValueError("unsupported cave mission limits")
        if request.vehicle.model_version!=bench_catalog().vehicle_model_version:
            raise ValueError("unsupported cave propulsion model")
        rejected=screen(request)
        if rejected is not None: return rejected
        installed_power=installed_power_w(request.vehicle.components.frame_id)
        supply_violation=(request.vehicle.propulsion_max_power_w+request.vehicle.avionics_power_w+installed_power
                          -request.vehicle.nominal_voltage_v*request.vehicle.battery_max_current_a)
        if supply_violation>0:
            return EvaluationResult(status="infeasible",metrics=Metrics(request.vehicle.cost_usd,request.vehicle.total_mass_kg,False),
                constraint_violations={"static.installed_supply_power_w":supply_violation},provenance=provenance(request),
                failure_code="INSTALLED_SUPPLY_LIMIT",failure_message="Installed sensing/compute and propulsion exceed the supply envelope")
        outcomes=[]
        for speed in (.8,1.3):
            for strategy in ("forward","panorama"):
                outcomes.append(run_cave(request.vehicle,spec,CaveBehavior(speed,strategy),request.seed))
                self.rollouts+=1
        feasible=[o for o in outcomes if o["success"] and o["time_s"]<=request.mission.max_time_s
                  and o["energy_wh"]<=request.vehicle.battery_energy_wh*(1-request.mission.energy_reserve_fraction)]
        best=min(feasible,key=lambda o:(o["time_s"],o["energy_wh"])) if feasible else min(outcomes,key=lambda o:o["distance_m"]*-1)
        return EvaluationResult(status="ok",metrics=Metrics(request.vehicle.cost_usd,request.vehicle.total_mass_kg,
            bool(feasible),best["time_s"],best["energy_wh"]),constraint_violations={
            "cave.task_completion":0. if feasible else 1.,
            "mission.time_s":best["time_s"]-request.mission.max_time_s,
            "mission.energy_wh":best["energy_wh"]-request.vehicle.battery_energy_wh*(1-request.mission.energy_reserve_fraction)},
            provenance=provenance(request),failure_code=None if feasible else best["failure_code"] or "MISSION_LIMIT",
            failure_message=None if feasible else "No behavior in the equal four-rollout protocol completed the cave mission",
            diagnostics={"selected_behavior":json.dumps(best["behavior"],sort_keys=True),
                         "selected_outcome":json.dumps(best,sort_keys=True),"inner_trials":json.dumps(outcomes,sort_keys=True),
                         "rollouts":"4","localization":"ideal velocity integration with seeded translational odometry noise; no SLAM",
                         "fidelity":FIDELITY})
