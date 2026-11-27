import numpy as np
import pytest

from task2drone.cave_world import CaveSpec, CaveWorld
from task2drone.cave_perception import MeasuredMap, ray_scan, integrate_scan, plan_path


def test_world_seed_identity_and_safe_stations():
    a = CaveWorld.generate(CaveSpec(layout="vault", seed=11))
    b = CaveWorld.generate(CaveSpec(layout="vault", seed=11))
    assert np.array_equal(a.solid, b.solid)
    assert not a.collides(a.start, .22)
    assert not a.collides(a.goal, .22)
    assert a.spec.identity != CaveSpec(layout="vault", seed=12).identity
    with pytest.raises(ValueError):
        CaveSpec(illumination_lux=-1.)


def test_scan_stops_at_first_wall_and_mapping_does_not_clear_behind():
    w = CaveWorld.generate(CaveSpec())
    w.solid[:] = False
    w.solid[10, :, :] = True
    origin = w.center((4, 5, 4))
    scan = ray_scan(w, origin, np.array([[1., 0., 0.]]), 8., .01, 0., np.random.default_rng(1))
    assert scan.hit[0]
    measured = MeasuredMap(w.shape, w.resolution)
    integrate_scan(measured, origin, scan)
    assert measured.cells[10, 5, 4] == 1
    assert measured.cells[11, 5, 4] == -1
    assert measured.cells[5, 5, 4] == 0


def test_planner_only_consumes_measured_map_and_avoids_occupied_cells():
    m = MeasuredMap((15, 12, 7), .4)
    m.cells[:] = 0
    m.cells[7, 1:10, :] = 1
    path = plan_path(m, (3, 5, 3), (11, 5, 3), radius_m=.1)
    assert path[0] == (3, 5, 3) and path[-1] == (11, 5, 3)
    assert all(m.cells[p] != 1 for p in path)
    assert any(p[1] == 10 for p in path)


def test_no_return_scan_does_not_invent_free_space():
    w = CaveWorld.generate(CaveSpec())
    origin = w.start
    scan = ray_scan(w, origin, np.array([[1., 0., 0.]]), 8., .01, 0.,
                    np.random.default_rng(1), dropout=1.)
    m = MeasuredMap(w.shape, w.resolution)
    integrate_scan(m, origin, scan)
    assert np.all(m.cells == -1)


def test_repeated_free_measurements_correct_an_isolated_noisy_hit():
    from task2drone.cave_perception import RangeScan
    m=MeasuredMap((15,8,8),.35)
    origin=m.center((2,4,4))
    false=RangeScan(np.array([[1.,0.,0.]]),np.array([1.4]),np.array([True]),np.array([True]))
    integrate_scan(m,origin,false)
    assert m.cells[6,4,4]==1
    free=RangeScan(np.array([[1.,0.,0.]]),np.array([3.]),np.array([False]),np.array([True]))
    for _ in range(4): integrate_scan(m,origin,free)
    assert m.cells[6,4,4]==0


def test_composite_hardware_mass_and_sensing_power():
    from task2drone.cave import cave_catalog, decode_assembly, cave_mission, installed_power_w
    from task2drone.catalog import build_vehicle
    from task2drone.models import CandidateDesign
    from task2drone.bench import bench_catalog
    cat=cave_catalog()
    frame=next(iter(cat.frames))
    f,b,c=decode_assembly(frame)
    mission=cave_mission(CaveSpec())
    v=build_vehicle(CandidateDesign(next(iter(cat.propulsion_pairs)),next(iter(cat.batteries)),frame),mission,cat)
    base=build_vehicle(CandidateDesign(v.components.propulsion_pair_id,v.components.battery_id,f),mission,bench_catalog())
    from task2drone.sensors import sensor_bundles, compute_catalog
    assert v.total_mass_kg-base.total_mass_kg == pytest.approx(sensor_bundles()[b].mass_kg+compute_catalog()[c].mass_kg)
    assert installed_power_w(frame)>0


def test_active_depth_does_not_fail_in_darkness_and_thermal_is_not_depth():
    from task2drone.cave import acquire
    w=CaveWorld.generate(CaveSpec(illumination_lux=0.))
    m=MeasuredMap(w.shape,w.resolution)
    info=acquire(w,m,w.start,w.start,"depth_thermal","lightweight",0.,"panorama",np.random.default_rng(2),.2)
    assert np.count_nonzero(m.cells!=-1)>100
    assert info["range_points"]>0
    assert info["target_detected"] is False


def test_cave_evaluation_reproduces_and_rejects_wrong_environment():
    from dataclasses import replace
    from task2drone.cave import (cave_catalog,cave_mission,cave_settings,CaveTaskEvaluator,BACKEND,FIDELITY)
    from task2drone.catalog import build_vehicle
    from task2drone.models import CandidateDesign,EvaluationRequest
    from task2drone.evaluation import validate_response
    s=CaveSpec()
    v=build_vehicle(CandidateDesign("emax_2207_1900_dal5046","tattu_1300_6s",
                    "estimated_5in~lidar_2d~lightweight"),cave_mission(s),cave_catalog())
    request=EvaluationRequest(v,cave_mission(s),0,BACKEND,FIDELITY,cave_settings(s))
    evaluator=CaveTaskEvaluator()
    a=evaluator.evaluate(request); b=evaluator.evaluate(request)
    assert a.to_dict()==b.to_dict()
    import json
    selected=json.loads(a.diagnostics["selected_outcome"])
    assert [r["observation_seed"] for r in selected["per_seed"]]==[0,17,29]
    assert a.metrics.success==all(r["outcome"]["success"] for r in selected["per_seed"])
    assert evaluator.rollouts==24
    validate_response(request,a)
    from task2drone.cave_study import OracleLookup
    from task2drone.evaluation import Trial
    lookup=OracleLookup([Trial(v.components,v,[request],[a],"evaluate",1,0,0.)])
    lower=replace(request,mission=replace(request.mission,max_cost_usd=1000.))
    projected=lookup.evaluate(lower)
    assert projected.metrics==a.metrics and projected.provenance.request_id!=a.provenance.request_id
    assert projected.diagnostics["actual_physics_rollouts"]=="0"
    too_cheap=replace(request,mission=replace(request.mission,max_cost_usd=100.))
    assert not lookup.evaluate(too_cheap).metrics.success
    with pytest.raises(ValueError):
        lookup.evaluate(replace(request,seed=17))
    with pytest.raises(ValueError):
        evaluator.evaluate(replace(request,mission=replace(request.mission,environment_id="other")))


def test_vertical_passage_requires_elevation_observations():
    from task2drone.cave import cave_catalog,cave_mission,run_cave,CaveBehavior
    from task2drone.catalog import build_vehicle
    from task2drone.models import CandidateDesign
    s=CaveSpec(layout="vault")
    outputs=[]
    for bundle in ("lidar_2d","depth"):
        v=build_vehicle(CandidateDesign("emax_2207_1900_dal5046","tattu_1300_6s",
                        f"estimated_5in~{bundle}~lightweight"),cave_mission(s),cave_catalog())
        outputs.append(run_cave(v,s,CaveBehavior(1.3,"forward")))
    assert not outputs[0]["success"] and outputs[1]["success"]


def test_light_changes_recognition_without_changing_active_range():
    from task2drone.cave import acquire
    from dataclasses import replace
    spec=CaveSpec(task="rescue",illumination_lux=0.)
    dark=CaveWorld.generate(spec); bright=CaveWorld.generate(replace(spec,illumination_lux=100.))
    origin=dark.target-np.array([1.4,0.,0.])
    def get(world,bundle):
        m=MeasuredMap(world.shape,world.resolution)
        o=acquire(world,m,origin,origin,bundle,"lightweight",0.,"forward",np.random.default_rng(3),.2)
        return o,m
    d,dm=get(dark,"depth"); b,bm=get(bright,"depth"); thermal,_=get(dark,"depth_thermal")
    assert np.array_equal(dm.cells,bm.cells)
    assert not d["target_detected"] and b["target_detected"] and thermal["target_detected"]


def test_declared_study_factorial_has_96_designs():
    from task2drone.cave_study import study_catalog
    from task2drone.search import DesignSpace
    assert DesignSpace(study_catalog()).size==96
    assert DesignSpace(study_catalog(full=True)).size==324


def test_requested_gap_has_exact_integer_voxel_width():
    for width,count in ((.7,2),(1.05,3),(1.4,4)):
        w=CaveWorld.generate(CaveSpec(gap_width_m=width))
        assert np.count_nonzero(~w.solid[17,:,5])==count
    with pytest.raises(ValueError): CaveSpec(gap_width_m=.701)


def test_rgb_panorama_pays_for_rotation_and_combined_sensors_share_it():
    from task2drone.cave import acquire
    from task2drone.sensors import sensor_catalog,compute_catalog
    from task2drone.cave_perception import sensor_directions
    w=CaveWorld.generate(CaveSpec(task="rescue",illumination_lux=100.))
    p=w.target+np.array([1.4,0.,0.])
    def get(bundle,strategy):
        return acquire(w,MeasuredMap(w.shape,w.resolution),p,p,bundle,"lightweight",0.,strategy,np.random.default_rng(3),.2)
    rgb=get("lidar_2d","panorama")
    assert rgb["latency_s"]>2*np.pi/1.8 and rgb["target_confirmed"]
    forward=get("depth_thermal","forward"); panorama=get("depth_thermal","panorama")
    sensors=sensor_catalog();cpu=compute_catalog()["lightweight"];d=sensors["d455"];th=sensors["lepton35"]
    points=len(sensor_directions(d.kind,d.fov_horizontal_deg,d.fov_vertical_deg,d.points_per_frame))
    frame=1/d.rate_hz+cpu.base_latency_s+points/cpu.points_per_second
    frame+=1/th.rate_hz+cpu.base_latency_s+th.points_per_frame/cpu.points_per_second
    assert panorama["latency_s"]-forward["latency_s"]==pytest.approx(7*frame+2*np.pi/1.8)


def test_lidar_3d_uses_actual_vertical_window():
    from task2drone.cave_perception import sensor_directions
    directions=sensor_directions("lidar_3d",360.,59.,288,vertical_center_deg=22.5)
    elevation=np.rad2deg(np.arcsin(directions[:,2]))
    assert elevation.min()==pytest.approx(-7.) and elevation.max()==pytest.approx(52.)


def test_heldout_refuses_partial_or_changed_source_before_creating_output(tmp_path):
    import json
    from task2drone.cave_validation import validate_suite
    (tmp_path/"summary.json").write_text(json.dumps({"complete":False,"cases":[]}))
    with pytest.raises(ValueError,match="complete"):
        validate_suite(tmp_path,tmp_path/"out")
    assert not (tmp_path/"out").exists()
    (tmp_path/"summary.json").write_text(json.dumps({"complete":True,"cases":[{"name":"a","generating_source_sha256":{}}]}))
    with pytest.raises(ValueError,match="differs"):
        validate_suite(tmp_path,tmp_path/"out")
