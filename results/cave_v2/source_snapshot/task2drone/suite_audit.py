"""Semantic cave evidence audit and exact-byte inventory for the result suite."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from dataclasses import replace

from .catalog import build_vehicle,BuildError,SyntheticCatalog
from .cave import BACKEND,FIDELITY,cave_settings,cave_mission
from .cave_world import CaveSpec
from .cave_study import cave_source_hashes,OracleLookup
from .evaluation import Trial,validate_response,EvaluationService
from .search import DesignSpace,SearchConfig,optimize
from .models import EvaluationRequest

FORMAT="task2drone-suite-inventory-v1"


def audit_cave(root):
    root=Path(root)
    document=json.loads((root/"summary.json").read_text())
    expected={"passage_dark","vault_dark","rescue_dark","rescue_bright"}
    cases=document["cases"]
    if not document["complete"] or document["failures"] or {c["name"] for c in cases}!=expected or len(cases)!=4:
        raise ValueError("Cave suite must contain exactly four complete cases")
    cat=SyntheticCatalog.from_dict(json.loads((root/"hardware_catalog.json").read_text()))
    space=DesignSpace(cat); total=0; native_count=0
    for case in cases:
        folder=root/case["name"]; spec=CaveSpec(**case["spec"])
        if case["generating_source_sha256"]!=cave_source_hashes(): raise ValueError("Generating cave source changed")
        with gzip.open(folder/"trials.jsonl.gz","rt") as f: trials=[Trial.from_dict(json.loads(line)) for line in f]
        if len(trials)!=space.size or {space.index(t.candidate) for t in trials}!=set(range(space.size)):
            raise ValueError("Cave oracle coverage is incomplete or duplicated")
        rollouts=0
        for trial in trials:
            mission=cave_mission(spec,budget_usd=1600.)
            try:
                vehicle=build_vehicle(trial.candidate,mission,cat)
            except BuildError as exc:
                if trial.stage!="build" or trial.build_failure_code!=exc.code: raise ValueError("Build failure mismatch")
                continue
            if vehicle!=trial.vehicle: raise ValueError("Resolved hardware differs from source catalog")
            if len(trial.requests)!=1 or len(trial.results)!=1: raise ValueError("Expected exactly one nominal seed")
            req,res=trial.requests[0],trial.results[0]
            if (req.mission!=mission or req.vehicle!=vehicle or req.seed!=0 or req.inner_loop_settings!=cave_settings(spec)
                or req.backend!=BACKEND or req.fidelity!=FIDELITY):
                raise ValueError("Cave experiment identity mismatch")
            validate_response(req,res)
            if trial.stage=="evaluate":
                outcomes=json.loads(res.diagnostics["inner_trials"])
                if len(outcomes)!=4 or res.diagnostics["rollouts"]!="4": raise ValueError("Behavior debit mismatch")
                best=json.loads(res.diagnostics["selected_outcome"])
                if best not in outcomes or best["time_s"]!=res.metrics.time_s or best["energy_wh"]!=res.metrics.energy_wh:
                    raise ValueError("Selected behavior metrics do not match raw trace")
                successes=[o for o in outcomes if o["success"]]
                if bool(successes)!=res.metrics.success: raise ValueError("Completion summary mismatch")
                if successes and best!=min(successes,key=lambda o:(o["time_s"],o["energy_wh"])):
                    raise ValueError("Selected behavior is not best in its portfolio")
                rollouts+=len(outcomes)
        if rollouts!=case["physics_rollouts"]: raise ValueError("Physics rollout total mismatch")
        total+=rollouts
        seen=set()
        for cell in case["cells"]:
            feasible=[t for t in trials if t.feasible and t.vehicle.cost_usd<=cell["budget_usd"]]
            best=min(feasible,key=lambda t:t.ranking("time_s"),default=None)
            if cell["feasible_designs"]!=len(feasible) or cell["best_candidate"]!=(best.candidate.to_dict() if best else None):
                raise ValueError("Budget envelope selection mismatch")
            if best is None:
                if cell["time_s"] is not None: raise ValueError("Empty budget has a time")
                continue
            for field,actual in (("time_s",best.results[0].metrics.time_s),("energy_wh",best.results[0].metrics.energy_wh),
                                 ("cost_usd",best.vehicle.cost_usd),("mass_kg",best.vehicle.total_mass_kg)):
                if cell[field]!=actual: raise ValueError("Budget metrics mismatch")
            flight=folder/cell["flight"]
            artifact=json.loads(flight.read_text())
            if EvaluationRequest.from_dict(artifact["request"])!=best.requests[0] or artifact["behavior"]!=json.loads(best.results[0].diagnostics["selected_behavior"]):
                raise ValueError("Winner artifact does not match evaluated selection")
            for field in ("time_s","energy_wh","success"):
                if artifact["outcome"][field]!=json.loads(best.results[0].diagnostics["selected_outcome"])[field]:
                    raise ValueError("Reproduced winner differs from raw trial")
            seen.add(cell["flight"])
        if len(seen)!=case["winner_reproduction_rollouts"]: raise ValueError("Reproduction count mismatch")
        # Recompute every optimizer outcome using cold logical caches. No new
        # dynamics; exact table queries are the declared benchmark fidelity.
        records=json.loads((folder/"searches.json").read_text())
        identities={(r["budget_usd"],r["summary"]["method"],r["summary"]["optimizer_seed"]) for r in records}
        expected_ids={(b,m,s) for b in (450.,800.,1250.) for m in ("exhaustive","random","evolutionary") for s in (0,1,2)}
        if identities!=expected_ids or len(records)!=len(expected_ids): raise ValueError("Algorithm comparison coverage mismatch")
        for record in records:
            s=record["summary"]
            svc=EvaluationService(cat,cave_mission(spec,budget_usd=record["budget_usd"]),OracleLookup(trials),max_evaluations=12,
                backend=BACKEND,fidelity=FIDELITY,inner_loop_settings=cave_settings(spec))
            run=optimize(svc,SearchConfig(method=s["method"],optimizer_seed=s["optimizer_seed"],population_size=6))
            actual=run.summary()
            for key in ("best_candidate","best_objective","candidate_trials","backend_evaluations","feasible_trials","stop_reason"):
                if actual[key]!=s[key]: raise ValueError("Offline search replay mismatch")
    native=root/"native"
    if not native.is_dir(): raise ValueError("Native verification outputs missing")
    hashes={hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*/winner_*.json")}
    checked=set()
    for path in native.glob("*.json"):
        data=json.loads(path.read_text())
        if data.get("format")!="task2drone-cave-native-v1": continue
        if data["input_sha256"] not in hashes: raise ValueError("Native result has no source winner")
        if not data["success"] or data["contact"] is not None: raise ValueError("A native finalist failed; report and investigate")
        checked.add(data["input_sha256"])
    if checked!=hashes: raise ValueError("A selected route is missing native verification")
    native_count=len(checked)
    return {"cases":len(cases),"candidate_trials":len(cases)*space.size,"physics_rollouts":total,
            "native_outputs":native_count,"offline_searches_recomputed":108}


def inventory(root):
    root=Path(root)
    return {str(p.relative_to(root)):{"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in sorted(root.rglob("*")) if p.is_file() and p!=root/"suite_manifest.json"}


def verify_inventory(root):
    root=Path(root); data=json.loads((root/"suite_manifest.json").read_text())
    if data.get("format")!=FORMAT or not data.get("files") or data["files"]!=inventory(root):
        raise ValueError("Result inventory, byte size or checksum mismatch")
    return {"files":len(data["files"]),"bytes":sum(v["bytes"] for v in data["files"].values())}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,default=Path("results"))
    p.add_argument("--seal",action="store_true");p.add_argument("--cave-only",action="store_true");a=p.parse_args()
    if a.cave_only: print(json.dumps(audit_cave(a.root/"cave_v2"),indent=2));return
    if a.seal:
        audit=audit_cave(a.root/"cave_v2")
        (a.root/"suite_manifest.json").write_text(json.dumps({"format":FORMAT,"cave_audit":audit,"files":inventory(a.root)},indent=2,sort_keys=True)+"\n")
    print(json.dumps(verify_inventory(a.root),indent=2))


if __name__=="__main__":main()
