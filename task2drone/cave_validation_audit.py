"""Independent checks for shared training, frozen holdouts and native outcomes."""
from collections import Counter
from dataclasses import asdict,replace
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from .cave_world import CaveSpec
from .cave import CaveBehavior,cave_catalog,cave_mission,decode_assembly
from .catalog import build_vehicle
from .models import CandidateDesign
from .evaluation import Trial


def audit_training_groups(groups):
    pairs={(float(g["behavior"]["cruise_m_s"]),g["behavior"]["scan_strategy"]) for g in groups}
    if len(groups)!=4 or pairs!={(s,p) for s in (.8,1.3) for p in ("forward","panorama")}:
        raise ValueError("Expected the four distinct pinned behavior proposals")
    debit=0
    for group in groups:
        if group["behavior"]!=asdict(CaveBehavior(**group["behavior"])):
            raise ValueError("Behavior differs from pinned protocol")
        seeds=group["per_seed"]
        if len(seeds)!=3 or [r["observation_seed"] for r in seeds]!=[0,17,29] or [r["seed"] for r in seeds]!=[0,17,29]:
            raise ValueError("Training seed coverage mismatch")
        raw=[r["outcome"] for r in seeds]
        if any(type(o["success"]) is not bool or any(not math.isfinite(o[k]) or o[k]<0 for k in ("time_s","energy_wh")) for o in raw):
            raise ValueError("Invalid training outcome metrics")
        if any(o["behavior"]!=group["behavior"] for o in raw):
            raise ValueError("A raw flight uses a different behavior")
        if group["success"]!=all(o["success"] for o in raw) or group["successes"]!=sum(o["success"] for o in raw):
            raise ValueError("Training completion aggregation mismatch")
        for name in ("time_s","energy_wh"):
            if not math.isclose(group[name],mean(o[name] for o in raw),rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError("Training metric aggregation mismatch")
        debit+=len(raw)
    return debit


def native_status(data):
    fields=("time_s","energy_wh","final_error_m","final_speed_m_s","rms_tracking_error_m",
            "max_tracking_error_m","saturation_fraction","usable_energy_wh","reference_time_s")
    if any(not math.isfinite(data[k]) or data[k]<0 for k in fields) or type(data["success"]) is not bool:
        raise ValueError("Invalid native outcome metrics")
    code=data["failure_code"]
    if data["success"]:
        if (code is not None or data["contact"] is not None or data["final_error_m"]>.25
            or data["final_speed_m_s"]>.30 or data["energy_wh"]>data["usable_energy_wh"]
            or data["time_s"]+.005<data["reference_time_s"]+1.):
            raise ValueError("Native success contradicts completion criteria")
        return "success"
    if code in ("SIMULATOR_ERROR","INVALID_STATE"): return "unknown"
    if code not in ("COLLISION","ENERGY_LIMIT","TIME_LIMIT","TRACKING_LIMIT"):
        raise ValueError("Unknown native failure category")
    return "mission_failure"


def audit_plan_rows(plan,rows):
    spec=CaveSpec(**plan["nominal_spec"])
    heldout=[r for r in rows if r["split"]=="heldout_layout_noise"]
    pairs={(r["layout_seed"],r["noise_seed"]) for r in heldout}
    if len(heldout)!=8 or pairs!={(i,900+i) for i in range(101,109)}:
        raise ValueError("Missing or duplicated reserved layout/noise pairs")
    for row in heldout:
        expected=replace(spec,seed=row["layout_seed"],odometry_noise_m=.004)
        if CaveSpec(**row["spec"])!=expected: raise ValueError("Heldout environment mismatch")
    stress=[r for r in rows if r["split"]=="stress"]
    changes={"matched_noise_control":{},"narrow":{"gap_width_m":.7},
             "low_reflectance":{"reflectivity":.05},"odometry_drift":{"odometry_noise_m":.01}}
    if len(stress)!=4 or {r["name"] for r in stress}!=set(changes):
        raise ValueError("Missing matched stress controls")
    for row in stress:
        if row["noise_seed"]!=501 or CaveSpec(**row["spec"])!=replace(spec,**changes[row["name"]]):
            raise ValueError("Stress comparison changes more than its declared factor")
    frame,bundle,compute=decode_assembly(plan["candidate"]["frame_id"])
    ablations=[r for r in rows if r["split"]=="remove_thermal_rebuild_hardware"]
    if len(ablations)!=int(bundle.endswith("_thermal")): raise ValueError("Sensor ablation coverage mismatch")
    candidate=CandidateDesign.from_dict(plan["candidate"])
    for row in ablations:
        expected=replace(candidate,frame_id=f"{frame}~{bundle[:-8]}~{compute}")
        if row["candidate"]!=expected.to_dict() or row["noise_seed"]!=0 or CaveSpec(**row["spec"])!=spec:
            raise ValueError("Sensor ablation changed a different input")
    if len(rows)!=12+len(ablations): raise ValueError("Unexpected validation rows")
    for row in rows:
        outcome=row["outcome"]
        if row["frozen_id"]!=plan["id"] or outcome["behavior"]!=plan["behavior"]:
            raise ValueError("Frozen behavior or plan identity changed")
        actual_candidate=CandidateDesign.from_dict(row.get("candidate",plan["candidate"]))
        vehicle=build_vehicle(actual_candidate,cave_mission(spec,budget_usd=1600.),cave_catalog())
        if any(not math.isfinite(outcome[k]) or outcome[k]<0 for k in ("time_s","energy_wh")):
            raise ValueError("Invalid validation metrics")
        if outcome["success"] and (outcome["failure_code"] is not None or outcome["time_s"]>spec.max_time_s
                                  or outcome["energy_wh"]>vehicle.battery_energy_wh*.85):
            raise ValueError("Validation success violates mission limits")
        if not outcome["success"] and not outcome["failure_code"]: raise ValueError("Unclassified mission failure")
    return {"frozen_id":plan["id"],"roles":plan["roles"],"trials":8,
            "successes":sum(r["outcome"]["success"] for r in heldout),
            "failures":dict(Counter(r["outcome"]["failure_code"] for r in heldout if not r["outcome"]["success"]))}


def audit_validation_archive(source,root):
    from .cave_study import cave_source_hashes
    source,root=Path(source),Path(root)
    report=json.loads((root/"summary.json").read_text())
    frozen=json.loads((root/"frozen.json").read_text())
    source_doc=json.loads((source/"summary.json").read_text())
    expected={}
    for case in source_doc["cases"]:
        with gzip.open(source/case["name"]/"trials.jsonl.gz","rt") as f: trials=[Trial.from_dict(json.loads(line)) for line in f]
        selected={}
        for cell in case["cells"]:
            if cell["best_candidate"]:
                c=CandidateDesign.from_dict(cell["best_candidate"]);key=c.to_json()
                if key not in selected: selected[key]=([],next(t for t in trials if t.candidate==c))
                selected[key][0].append("winner_budget_"+str(int(cell["budget_usd"])))
        baseline=CandidateDesign("emax_2207_1900_dal5046","tattu_1300_6s","estimated_5in~lidar_2d~lightweight")
        key=baseline.to_json()
        if key not in selected:selected[key]=([],next(t for t in trials if t.candidate==baseline))
        selected[key][0].append("fixed_2d_baseline")
        for roles,trial in selected.values():
            if "selected_behavior" not in trial.results[0].diagnostics: continue
            identity=case["name"]+":"+hashlib.sha256(trial.candidate.to_json().encode()).hexdigest()[:12]
            expected[identity]={"id":identity,"roles":roles,"candidate":trial.candidate.to_dict(),
                "behavior":json.loads(trial.results[0].diagnostics["selected_behavior"]),
                "nominal_success":trial.feasible,"nominal_spec":case["spec"]}
    if len(frozen)!=len(expected) or {p["id"]:p for p in frozen}!=expected:
        raise ValueError("Frozen selections or roles do not match the training campaign")
    with gzip.open(root/"flights.jsonl.gz","rt") as f: rows=[json.loads(line) for line in f]
    if {r["frozen_id"] for r in rows}!=set(expected): raise ValueError("Unexpected or missing frozen plans")
    actual=[audit_plan_rows(p,[r for r in rows if r["frozen_id"]==p["id"]]) for p in frozen]
    if actual!=report["plans"] or len(rows)!=report["physics_rollouts"]:
        raise ValueError("Validation summary does not reconcile with raw flights")
    required={"summary.json"}|{case["name"]+"/trials.jsonl.gz" for case in source_doc["cases"]}
    if set(report["source_files_sha256"])!=required: raise ValueError("Missing validation source hashes")
    for name,digest in report["source_files_sha256"].items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest()!=digest: raise ValueError("Validation source changed")
    if report["generating_source_sha256"]!=cave_source_hashes(): raise ValueError("Validation implementation changed")
    own=Path(__file__).with_name("cave_validation.py")
    if report["validation_source_sha256"]!=hashlib.sha256(own.read_bytes()).hexdigest():
        raise ValueError("Validation runner source changed")
    return {"frozen_plans":len(frozen),"physics_rollouts":len(rows),"heldout_flights":8*len(frozen)}
