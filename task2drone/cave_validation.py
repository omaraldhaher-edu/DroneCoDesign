"""Freeze cave behavior/hardware before new layout and observation seeds."""
from __future__ import annotations

import argparse
from dataclasses import asdict,replace
import gzip
import hashlib
import json
from pathlib import Path
from collections import Counter

from .catalog import build_vehicle
from .cave import CaveBehavior,cave_catalog,cave_mission,run_cave,decode_assembly
from .cave_world import CaveSpec
from .evaluation import Trial
from .models import CandidateDesign
from .runtime import runtime_provenance
from .cave_study import cave_source_hashes


def validate_suite(source,output):
    source,output=Path(source),Path(output)
    source_summary=json.loads((source/"summary.json").read_text())
    if source_summary.get("complete") is not True or source_summary.get("failures"):
        raise ValueError("Heldout validation requires a complete source suite")
    cases=source_summary["cases"]
    if not cases or len({c["name"] for c in cases})!=len(cases):
        raise ValueError("Source cases must be nonempty and unique")
    sources=cave_source_hashes()
    if any(c["generating_source_sha256"]!=sources for c in cases):
        raise ValueError("Heldout implementation differs from the generating cave sources")
    output.mkdir(parents=True,exist_ok=False)
    start=runtime_provenance()
    rows=[]; frozen=[]
    manifest_sources={"summary.json":hashlib.sha256((source/"summary.json").read_bytes()).hexdigest()}
    for case in cases:
        root=source/case["name"]
        source_file=root/"trials.jsonl.gz"
        manifest_sources[str(source_file.relative_to(source))]=hashlib.sha256(source_file.read_bytes()).hexdigest()
        with gzip.open(source_file,"rt") as f: trials=[Trial.from_dict(json.loads(line)) for line in f]
        spec=CaveSpec(**case["spec"])
        selected={}
        for cell in case["cells"]:
            if cell["best_candidate"]:
                c=CandidateDesign.from_dict(cell["best_candidate"])
                key=c.to_json(); role="winner_budget_"+str(int(cell["budget_usd"]))
                if key in selected: selected[key][0].append(role)
                else: selected[key]=([role],next(t for t in trials if t.candidate==c))
        baseline=next(t for t in trials if t.candidate==CandidateDesign("emax_2207_1900_dal5046","tattu_1300_6s","estimated_5in~lidar_2d~lightweight"))
        key=baseline.candidate.to_json()
        if key in selected: selected[key][0].append("fixed_2d_baseline")
        else: selected[key]=(["fixed_2d_baseline"],baseline)
        for roles,trial in selected.values():
            if not trial.results or "selected_behavior" not in trial.results[0].diagnostics: continue
            behavior=CaveBehavior(**json.loads(trial.results[0].diagnostics["selected_behavior"]))
            identity=f"{case['name']}:{hashlib.sha256(trial.candidate.to_json().encode()).hexdigest()[:12]}"
            frozen.append({"id":identity,"candidate":trial.candidate.to_dict(),"behavior":asdict(behavior),
                           "roles":roles,"nominal_success":trial.feasible,"nominal_spec":asdict(spec)})
            for index in range(101,109):
                test_spec=replace(spec,seed=index,odometry_noise_m=.004)
                result=run_cave(trial.vehicle,test_spec,behavior,seed=900+index)
                rows.append({"frozen_id":identity,"split":"heldout_layout_noise","layout_seed":index,
                             "noise_seed":900+index,"spec":asdict(test_spec),"outcome":result})
            for name,values in (("matched_noise_control",{}),("narrow",{"gap_width_m":.7}),
                                ("low_reflectance",{"reflectivity":.05}),
                                ("odometry_drift",{"odometry_noise_m":.01})):
                test_spec=replace(spec,**values)
                result=run_cave(trial.vehicle,test_spec,behavior,seed=501)
                rows.append({"frozen_id":identity,"split":"stress","name":name,"noise_seed":501,
                             "spec":asdict(test_spec),"outcome":result})
            # Remove thermal while rebuilding real mass, power and cost. This
            # is a sensor-bundle ablation, with unchanged gains/search behavior.
            frame,bundle,compute=decode_assembly(trial.candidate.frame_id)
            if bundle.endswith("_thermal"):
                candidate=replace(trial.candidate,frame_id=f"{frame}~{bundle[:-8]}~{compute}")
                v=build_vehicle(candidate,cave_mission(spec,budget_usd=1600.),cave_catalog())
                result=run_cave(v,spec,behavior,seed=0)
                rows.append({"frozen_id":identity,"split":"remove_thermal_rebuild_hardware",
                             "candidate":candidate.to_dict(),"spec":asdict(spec),"noise_seed":0,"outcome":result})
    (output/"frozen.json").write_text(json.dumps(frozen,indent=2,sort_keys=True)+"\n")
    with gzip.open(output/"flights.jsonl.gz","wt") as f:
        for r in rows:f.write(json.dumps(r,sort_keys=True,allow_nan=False)+"\n")
    summaries=[]
    for plan in frozen:
        data=[r for r in rows if r["frozen_id"]==plan["id"] and r["split"]=="heldout_layout_noise"]
        summaries.append({"frozen_id":plan["id"],"roles":plan["roles"],"trials":len(data),
            "successes":sum(r["outcome"]["success"] for r in data),
            "failures":dict(Counter(r["outcome"]["failure_code"] for r in data if not r["outcome"]["success"]))})
    end=runtime_provenance()
    if sources!=cave_source_hashes(): raise ValueError("Cave source changed during heldout execution")
    summary={"format":"task2drone-cave-validation-v1","plans":summaries,"physics_rollouts":len(rows),
             "source_files_sha256":manifest_sources,"provenance":start,"provenance_end":end,"generating_source_sha256":sources,
             "validation_source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "scope":"Eight declared layout/noise seed pairs per frozen hardware/behavior; limited procedural generalization, no calibrated population probability"}
    (output/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--source",type=Path,default=Path("results/cave_v3"))
    p.add_argument("--output",type=Path,default=Path("results/cave_validation_v3"));a=p.parse_args()
    print(json.dumps(validate_suite(a.source,a.output),indent=2))


if __name__=="__main__":main()
