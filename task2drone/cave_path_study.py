"""Compare continuous native execution against the nine archived cave routes.

The sensor-policy search is unchanged. These are paired state-feedback route
executions, not new hardware-selection or held-out perception experiments.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .cave_replay import load_artifact, verify_flight, SMOOTH_FIDELITY
from .runtime import runtime_provenance


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def motion_metrics(outcome):
    samples=np.asarray(outcome["trajectory"],float)
    if not len(samples):
        return {"slow_fraction_below_0.1_m_s":None,"sampled_max_speed_m_s":None,"sampled_distance_m":None}
    times=samples[:,0];speed=np.linalg.norm(samples[:,8:11],axis=1)
    dt=np.diff(times)
    slow=(speed<.1).astype(float)
    return {
        "slow_fraction_below_0.1_m_s":float(np.sum(dt*(slow[:-1]+slow[1:])/2)/(times[-1]-times[0])) if len(samples)>1 and times[-1]>times[0] else None,
        "sampled_max_speed_m_s":float(speed.max()),
        "sampled_distance_m":float(np.linalg.norm(np.diff(samples[:,1:4],axis=0),axis=1).sum()),
    }


def run(source, output, *, videos=False):
    source=Path(source);output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    old_manifest=json.loads((source/"native/run_manifest.json").read_text())
    manifest={
        "format":"task2drone-cave-path-comparison-v1", "source":str(source),
        "execution_provenance":runtime_provenance(),"native_fidelity":SMOOTH_FIDELITY,
        "protocol":{
            "scope":"Same nine saved seed-0 measured routes, native state feedback; no sensor-policy retraining or hardware reranking.",
            "max_speed_m_s":.9,"max_acceleration_m_s2":1.2,
            "yaw_rate_limit_rad_s":1.,"max_tracking_error_m":.05,
            "clearance":"Recorded measured map; occupied, unknown and exterior block new geometry. Uncertified original straight segments are retained and checked in native physics.",
            "legacy_max_speed_m_s":.5,"legacy_max_acceleration_m_s2":1.5,
            "legacy_minimum_segment_s":1.2,"settle_s":1.,
            "comparison":"Both trajectory shape and timing limits change; this is the delivered execution comparison, not an isolated smoothing ablation.",
            "slow_fraction":"Time-weighted trapezoid estimate from native velocity samples (about 50 ms); threshold 0.1 m/s, includes settling and required turnarounds.",
        },
        "generating_source_sha256":{},"runs":[],"complete":False,
    }
    repo=Path(__file__).resolve().parents[1]
    for path in sorted(list((repo/"task2drone").rglob("*.py"))+list((repo/"sim/codesign_sim").rglob("*.py"))):
        manifest["generating_source_sha256"][str(path.relative_to(repo))]=digest(path)
    write_json(output/"manifest.json",manifest)
    for entry in old_manifest["runs"]:
        flight=source/entry["winner_artifact"];baseline=source/entry["native_result"]
        if digest(flight)!=entry["winner_sha256"] or digest(baseline)!=entry["native_result_sha256"]:
            raise ValueError("Archived paired inputs changed")
        old=json.loads(baseline.read_text())
        if old["input_sha256"]!=entry["winner_sha256"]:raise ValueError("Legacy route mismatch")
        name=baseline.stem
        video=output/f"{name}.mp4" if videos and name in ("rescue_dark_1250","vault_dark_1250") else None
        new=asdict(verify_flight(load_artifact(flight),video_path=video))
        result=output/f"{name}.json";write_json(result,new)
        row={"name":name,"winner_artifact":str(flight),"winner_sha256":digest(flight),
             "legacy_result":str(baseline),"legacy_sha256":digest(baseline),
             "smooth_result":result.name,"smooth_sha256":digest(result),
             "legacy":{k:old[k] for k in ("success","time_s","energy_wh","max_tracking_error_m")},
             "smooth":{k:new[k] for k in ("success","failure_code","contact","time_s","energy_wh","max_tracking_error_m","reference_metrics")},
             "legacy_motion":motion_metrics(old),"smooth_motion":motion_metrics(new),
             "time_reduction_fraction":1-new["time_s"]/old["time_s"] if new["success"] and old["success"] and old["time_s"]>0 else None,
             "energy_reduction_fraction":1-new["energy_wh"]/old["energy_wh"] if new["success"] and old["success"] and old["energy_wh"]>0 else None}
        if video and video.is_file() and video.with_suffix(".png").is_file():
            row["video"]={"path":video.name,"sha256":digest(video),
                          "snapshot":video.with_suffix(".png").name,"snapshot_sha256":digest(video.with_suffix(".png"))}
        manifest["runs"].append(row);write_json(output/"manifest.json",manifest)
        print(f"{name}: success={new['success']} {old['time_s']:.2f} -> {new['time_s']:.2f} s",flush=True)
    # A new execution of one unchanged legacy route controls against a runtime or scorer change.
    control=next(r for r in manifest["runs"] if r["name"]=="rescue_dark_1250")
    repeated=asdict(verify_flight(load_artifact(Path(control["winner_artifact"])),trajectory_mode="legacy"))
    write_json(output/"legacy_control.json",repeated)
    archived=json.loads(Path(control["legacy_result"]).read_text())
    fields=("time_s","energy_wh","reference_time_s","max_tracking_error_m","final_error_m")
    differences={k:repeated[k]-archived[k] for k in fields}
    matches=repeated["success"]==archived["success"] and repeated["contact"]==archived["contact"] and all(abs(v)<1e-8 for v in differences.values())
    manifest["legacy_control"]={"source":control["legacy_result"],"path":"legacy_control.json",
        "sha256":digest(output/"legacy_control.json"),"matches_archive":matches,"metric_differences":differences}
    manifest["physics_executions"]={"new_smooth":len(manifest["runs"]),"legacy_control":1,
        "with_rendering":sum("video" in r for r in manifest["runs"]),"total":len(manifest["runs"])+1,
        "scope":"This comparison only; regression tests and historical executions are separate."}
    manifest["complete"]=True;manifest["execution_provenance_end"]=runtime_provenance()
    write_json(output/"manifest.json",manifest)
    if not matches:raise ValueError("Legacy control differs from the archive; inspect before interpreting the comparison")
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("results/cave_v3"))
    parser.add_argument("--output",type=Path,required=True,help="new output directory; never overwrites an archive")
    parser.add_argument("--videos",action="store_true",help="render the two selected native flights during verification")
    args=parser.parse_args();run(args.source,args.output,videos=args.videos)
    return 0


if __name__=="__main__":raise SystemExit(main())
