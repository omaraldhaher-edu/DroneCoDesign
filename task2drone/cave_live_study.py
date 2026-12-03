"""Exhaustive native cave co-design with frozen behavior and layout splits."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

from .cave import cave_catalog, cave_mission, decode_assembly, installed_power_w
from .cave_live import BACKEND, BEHAVIORS, FIDELITY, LiveBehavior, LiveSpec, fly
from .cave_study import OracleLookup, study_catalog
from .evaluation import EvaluationService, Trial
from .feasibility import screen
from .models import CandidateDesign, EvaluationResult, Metrics
from .provenance import provenance
from .runtime import runtime_provenance
from .search import DesignSpace, SearchConfig, optimize
from .sensors import catalog_hash, sensor_bundles

TRAIN = ((0,0), (11,17))
RESERVED = ((101,1017), (102,1029), (103,1031), (104,1049))
CAPS = (450., 800., 1250., 1600.)
CASES = {"branch_bright": LiveSpec("branch", 20.),
         "branch_dark": LiveSpec("branch", .01),
         "shaft_dark": LiveSpec("shaft", .01)}
FIXED = CandidateDesign("emax_2207_1900_dal5046", "tattu_1300_6s",
                        "estimated_5in~depth_thermal~lightweight")


def settings(spec):
    return {"live_spec": json.dumps(asdict(spec), sort_keys=True),
            "training_pairs": json.dumps(TRAIN), "behaviors": json.dumps([asdict(b) for b in BEHAVIORS]),
            "sensor_catalog_sha256": catalog_hash()}


class LiveEvaluator:
    def evaluate(self, request):
        if request.backend != BACKEND or request.fidelity != FIDELITY:
            raise ValueError("wrong native cave fidelity or backend")
        spec = LiveSpec(**json.loads(request.inner_loop_settings["live_spec"]))
        if request.inner_loop_settings != settings(spec) or request.mission != cave_mission(
                spec, budget_usd=request.mission.max_cost_usd, max_mass_kg=request.mission.max_mass_kg):
            raise ValueError("unsupported mission, settings or catalog identity")
        rejected = screen(request)
        if rejected is not None:
            return rejected

        vehicle = request.vehicle
        _, bundle, _ = decode_assembly(vehicle.components.frame_id)
        deficit = (vehicle.propulsion_max_power_w + vehicle.avionics_power_w
                   + installed_power_w(vehicle.components.frame_id)
                   - vehicle.nominal_voltage_v*vehicle.battery_max_current_a)
        reason = None
        if deficit > 0:
            reason = ("INSTALLED_SUPPLY_LIMIT", "Installed electronics exceed the bench supply envelope", deficit)
        elif spec.illumination_lux < 1 and "lepton35" not in sensor_bundles()[bundle].sensor_ids:
            reason = ("IMAGER_UNAVAILABLE", "Under the model RGB cannot recognise the marker at this light level", 1.)
        if reason:
            code, message, violation = reason
            return EvaluationResult("infeasible", Metrics(vehicle.cost_usd, vehicle.total_mass_kg, False),
                                    {"live.static":violation}, provenance(request),
                                    failure_code=code, failure_message=message, diagnostics={"native_runs":"0"})

        behaviors = []
        for behavior in BEHAVIORS:
            runs = []
            for layout_seed, observation_seed in TRAIN:
                noise = request.seed*100_000 + observation_seed
                outcome = fly(vehicle, replace(spec, seed=spec.seed+layout_seed), behavior, noise)
                runs.append({"layout_seed":spec.seed+layout_seed, "observation_seed":noise, **outcome})
            completed = [r for r in runs if r["success"]]
            behaviors.append({"behavior":asdict(behavior), "runs":runs, "success_count":len(completed),
                              "time_s":mean(r["time_s"] for r in (completed or runs)),
                              "energy_wh":mean(r["energy_wh"] for r in (completed or runs))})
        best = min(behaviors, key=lambda b: (-b["success_count"], b["time_s"], b["energy_wh"]))
        invalid = any(r["failure_code"] in ("INVALID_STATE", "SIMULATOR_ERROR")
                      for b in behaviors for r in b["runs"])
        success = best["success_count"] == len(TRAIN) and not invalid
        failure = "NATIVE_SOLVER_FAILURE" if invalid else next((r["failure_code"] for r in best["runs"] if not r["success"]), None)
        return EvaluationResult(
            status="failed" if invalid else "ok", metrics=Metrics(vehicle.cost_usd, vehicle.total_mass_kg, success,
                                          best["time_s"], best["energy_wh"]),
            constraint_violations={"live.completion":0. if success else 1.},
            provenance=provenance(request), failure_code=failure,
            failure_message=(None if success else
                             "Native numerical failure left a behavior comparison unresolved" if invalid else
                             "No common behavior completed both training layouts"),
            diagnostics={"behavior_trials": json.dumps(behaviors, allow_nan=False),
                         "selected_behavior":json.dumps(best["behavior"]), "native_runs":str(len(BEHAVIORS)*len(TRAIN))})


def _evaluate(case, index, full):
    catalog = study_catalog(full)
    spec = CASES[case]
    service = EvaluationService(catalog, cave_mission(spec, budget_usd=CAPS[-1]), LiveEvaluator(),
                                max_evaluations=1, backend=BACKEND, fidelity=FIDELITY,
                                inner_loop_settings=settings(spec))
    trial = service.evaluate(DesignSpace(catalog).candidate(index))
    return case, index, trial.to_dict()


def _winner(trial, index):
    result = trial.results[0]
    return {"index":index,"candidate":trial.candidate.to_dict(),"cost_usd":trial.vehicle.cost_usd,
            "mass_kg":trial.vehicle.total_mass_kg,"success":trial.feasible,"time_s":result.metrics.time_s,
            "energy_wh":result.metrics.energy_wh, "behavior":json.loads(result.diagnostics["selected_behavior"])}


def _frozen(case, row, vehicle):
    spec = CASES[case]
    behavior = LiveBehavior(**row["behavior"])
    return [{"layout_seed":layout, "observation_seed":seed,
             **fly(vehicle, replace(spec, seed=layout), behavior, seed)}
            for layout, seed in RESERVED]


def _summarize(case, trials, pool, folder, catalog):
    spec = CASES[case]
    eligible = [(i,t) for i,t in trials if t.feasible]
    eligible.sort(key=lambda it:(it[1].results[0].metrics.time_s, it[1].results[0].metrics.energy_wh,
                                 it[1].vehicle.cost_usd,it[0]))
    winners, chosen = [], {}
    fixed = next(((i,t) for i,t in trials if t.candidate == FIXED and t.results and "selected_behavior" in t.results[0].diagnostics), None)
    for cap in CAPS:
        candidates = [(i,t) for i,t in eligible if t.vehicle.cost_usd <= cap]
        winner = None
        if candidates:
            idx, trial = candidates[0]
            winner = _winner(trial, idx)
            chosen[idx] = (winner, trial.vehicle)
        base = _winner(fixed[1], fixed[0]) if fixed and fixed[1].vehicle.cost_usd <= cap else None
        winners.append({"budget_usd":cap, "feasible_designs":len(candidates), "winner":winner, "fixed":base})
    if fixed:
        chosen[fixed[0]] = (_winner(fixed[1], fixed[0]), fixed[1].vehicle)
    validation = {}
    submitted = {pool.submit(_frozen, case, row, vehicle):i for i,(row,vehicle) in chosen.items()}
    for task in as_completed(submitted):
        validation[str(submitted[task])] = task.result()
    counts = Counter()
    for _, trial in trials:
        if trial.stage == "build":
            counts["build:" + trial.build_failure_code] += 1
        elif trial.feasible:
            counts["feasible"] += 1
        else:
            counts[trial.results[0].failure_code or trial.results[0].status] += 1
    algorithm_results = []
    oracle = OracleLookup([trial for _,trial in trials])
    # Algorithms get the same logical lookup cap against the executed native
    # oracle. The exhaustive dataset above is the independent reference.
    for method in ("exhaustive","random","evolutionary"):
        for seed in (0,1,2):
            svc = EvaluationService(catalog, cave_mission(spec, budget_usd=CAPS[-1]), oracle, max_evaluations=36,
                                    backend=BACKEND, fidelity=FIDELITY, inner_loop_settings=settings(spec))
            run = optimize(svc, SearchConfig(method=method, optimizer_seed=seed))
            best = run.best
            algorithm_results.append({"method":method,"optimizer_seed":seed,"queries":run.backend_evaluations,
                                      "physics_runs":0, "best":None if best is None else
                                      _winner(best, DesignSpace(catalog).index(best.candidate))})
    training = sum(int(t.results[0].diagnostics.get("native_runs",0)) for _,t in trials if t.results)
    summary = {"case":case,"spec":asdict(spec),"candidates":len(trials),"native_training_runs":training,
               "failures_and_feasible":dict(counts), "budgets":winners,"reserved":validation,
               "reserved_native_runs":sum(map(len, validation.values())), "offline_algorithms":algorithm_results}
    (folder/f"{case}.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


def study(output, workers, full=True, cases=tuple(CASES), *, resume=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    catalog = study_catalog(full)
    size = DesignSpace(catalog).size
    repo = Path(__file__).resolve().parents[1]
    paths = ("task2drone/cave_live.py","task2drone/cave_trajectory.py","task2drone/cave_live_study.py",
             "sim/codesign_sim/controller.py","sim/codesign_sim/tracking_controller.py","task2drone/cave_replay.py")
    config = {"cases": list(cases),"catalog_id":catalog.catalog_id,"catalog_size":size,"training":TRAIN,
              "reserved":RESERVED,"behaviors":[asdict(b) for b in BEHAVIORS],"backend":BACKEND,"fidelity":FIDELITY,
              "source_sha256":{p:hashlib.sha256((repo/p).read_bytes()).hexdigest() for p in paths}}
    config = json.loads(json.dumps(config))
    protocol = output/"protocol.json"
    if resume and protocol.exists() and json.loads(protocol.read_text()) != config:
        raise ValueError("saved experiment differs from current code or protocol")
    summary_path = output/"summary.json"
    if resume and summary_path.exists():
        saved = json.loads(summary_path.read_text())
        if saved.get("complete") and saved.get("protocol") == config and (output/"trials.jsonl.gz").is_file():
            return saved
    protocol.write_text(json.dumps(config, indent=2)+"\n")
    journal = output/"trials.jsonl"
    collected = {case:{} for case in cases}
    if resume and journal.exists():
        for line in journal.read_text().splitlines():
            case, idx, trial = json.loads(line)
            collected[case][idx] = Trial.from_dict(trial)
    with ProcessPoolExecutor(max_workers=workers) as pool, journal.open("a") as log:
        jobs = {pool.submit(_evaluate, case, i, full) for case in cases for i in range(size)
                if i not in collected[case]}
        print(f"Catalog {size}, cases {len(cases)}, remaining {len(jobs)} candidate evaluations", flush=True)
        for n, job in enumerate(as_completed(jobs), 1):
            case, idx, row = job.result()
            log.write(json.dumps((case,idx,row), allow_nan=False)+"\n")
            log.flush()
            collected[case][idx] = Trial.from_dict(row)
            if n % 24 == 0 or n==len(jobs):
                print(f"{n}/{len(jobs)} candidates complete", flush=True)
        summaries = [_summarize(case, sorted(collected[case].items()),pool,output,catalog) for case in cases]
    with journal.open("rb") as source, gzip.open(output/"trials.jsonl.gz","wb",compresslevel=6) as destination:
        while block := source.read(1024*1024):
            destination.write(block)
    result = {"protocol":config,"complete":True,"runtime":runtime_provenance(),"cases":summaries}
    pending = output/"summary.pending"
    pending.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    pending.replace(summary_path)
    journal.unlink()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--representative",action="store_true")
    parser.add_argument("--cases",nargs="+",choices=CASES,default=list(CASES))
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.cases)) != len(args.cases):
        parser.error("positive worker count and distinct cases are required")
    study(args.output,args.workers,not args.representative,tuple(args.cases),resume=args.resume)


if __name__ == "__main__":
    main()
