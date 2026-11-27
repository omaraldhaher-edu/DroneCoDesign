"""Reproducible cave oracles, cost envelopes and offline search comparisons."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path

from .cave import (BACKEND,FIDELITY,CaveBehavior,CaveTaskEvaluator,cave_catalog,cave_mission,
                   cave_settings,decode_assembly,run_cave)
from .cave_world import CaveSpec
from .evaluation import EvaluationService, Trial
from .models import CandidateDesign, EvaluationResult
from .provenance import provenance
from .runtime import runtime_provenance
from .search import SearchConfig,optimize,DesignSpace
from .sensors import catalog_payload
from .feasibility import screen


def cave_source_hashes():
    root=Path(__file__).parent
    names=("cave.py","cave_world.py","cave_perception.py","cave_navigation.py","cave_study.py","sensors.py",
           "models.py","catalog.py","bench.py","evaluation.py","search.py","feasibility.py","provenance.py")
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def study_catalog(full=False):
    cat=cave_catalog()
    if full: return cat
    # A declared 96-design representative factorial; full 324-design catalog is
    # available with --full. Include compact/wide frames and both prop sizes.
    return replace(cat,
        propulsion_pairs={k:v for k,v in cat.propulsion_pairs.items() if k in ("emax_2207_1900_dal5046","emax_2807_1300_hq743")},
        batteries={k:v for k,v in cat.batteries.items() if k in ("tattu_1300_6s","tattu_2200_6s")},
        frames={k:v for k,v in cat.frames.items() if decode_assembly(k)[0] in ("estimated_5in","estimated_7in")},
        catalog_id=cat.catalog_id+":representative96")


class OracleLookup:
    """Offline deterministic search study: logical calls, zero new flights.

    Only a lower cost constraint may differ from the generating request. Each
    algorithm still receives a fresh EvaluationService/cache and equal call cap.
    No wall-time or additional-flight advantage is claimed for table lookups.
    """
    def __init__(self,trials):
        self.table={t.candidate.to_json():t for t in trials if t.stage=="evaluate"}

    def evaluate(self,request):
        trial=self.table[request.vehicle.components.to_json()]
        original=trial.requests[0]
        if (request.vehicle.to_dict()!=original.vehicle.to_dict() or request.seed!=original.seed
            or request.backend!=original.backend or request.fidelity!=original.fidelity
            or request.inner_loop_settings!=original.inner_loop_settings
            or replace(request.mission,max_cost_usd=original.mission.max_cost_usd)!=original.mission
            or request.mission.max_cost_usd>original.mission.max_cost_usd):
            raise ValueError("oracle lookup cannot substitute a different experiment")
        rejected=screen(request)
        if rejected is not None: return rejected
        result=trial.results[0]
        return replace(result,provenance=provenance(request),diagnostics=dict(result.diagnostics,
            oracle_table_lookup="true",actual_physics_rollouts="0"))


def _save_json(path,value):
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")


def run_case(name,spec,output,full=False,algorithm_budget=12,seeds=(0,1,2)):
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    cat=study_catalog(full); mission=cave_mission(spec,budget_usd=1600.)
    evaluator=CaveTaskEvaluator(); started=runtime_provenance(); generating_sources=cave_source_hashes()
    service=EvaluationService(cat,mission,evaluator,max_evaluations=DesignSpace(cat).size,
        backend=BACKEND,fidelity=FIDELITY,inner_loop_settings=cave_settings(spec))
    oracle=optimize(service,SearchConfig(method="exhaustive"))
    _save_json(output/"oracle.json",oracle.summary())
    with gzip.open(output/"trials.jsonl.gz","wt") as handle:
        for t in oracle.trials: handle.write(json.dumps(t.to_dict(),sort_keys=True,allow_nan=False)+"\n")
    cells=[]; winners={}
    for budget in (450.,800.,1250.):
        feasible=[t for t in oracle.trials if t.feasible and t.vehicle.cost_usd<=budget]
        best=min(feasible,key=lambda t:t.ranking("time_s"),default=None)
        baseline=next((t for t in oracle.trials if t.candidate==CandidateDesign("emax_2207_1900_dal5046",
            "tattu_1300_6s","estimated_5in~lidar_2d~lightweight")),None)
        record={"budget_usd":budget,"feasible_designs":len(feasible),"total_designs":len(oracle.trials),
            "status":"feasible" if best else "no_success_in_tested_catalog_protocol",
            "best_candidate":best.candidate.to_dict() if best else None,
            "time_s":best.objective_value("time_s") if best else None,
            "energy_wh":best.objective_value("energy_wh") if best else None,
            "baseline_time_s":baseline.objective_value("time_s") if baseline and baseline.vehicle.cost_usd<=budget else None,
            "cost_usd":best.vehicle.cost_usd if best else None,
            "mass_kg":best.vehicle.total_mass_kg if best else None}
        if best:
            key=best.candidate.to_json()
            if key not in winners:
                behavior=CaveBehavior(**json.loads(best.results[0].diagnostics["selected_behavior"]))
                aggregate=json.loads(best.results[0].diagnostics["selected_outcome"])
                replay_seed=aggregate["per_seed"][0]["observation_seed"]
                outcome=run_cave(best.vehicle,spec,behavior,replay_seed,record=True)
                reference=aggregate["per_seed"][0]["outcome"]
                if not outcome["success"] or outcome["time_s"]!=reference["time_s"] or outcome["energy_wh"]!=reference["energy_wh"]:
                    raise ValueError("selected cave behavior did not reproduce")
                path=f"winner_{len(winners)}.json"
                _save_json(output/path,{"format":"task2drone-cave-flight-v1","request":best.requests[0].to_dict(),
                    "spec":asdict(spec),"behavior":asdict(behavior),"outcome":outcome,
                    "reproduction_seed":replay_seed,"training_aggregate":aggregate})
                winners[key]=path
            record["flight"]=winners[key]
        cells.append(record)
    # No extra physics: compare search quality against an already executed,
    # complete deterministic oracle. Preserve this distinction in all captions.
    comparisons=[]
    for budget in (450.,800.,1250.):
        for method in ("exhaustive","random","evolutionary"):
            for seed in seeds:
                svc=EvaluationService(cat,replace(mission,max_cost_usd=budget),OracleLookup(oracle.trials),
                    max_evaluations=algorithm_budget,backend=BACKEND,fidelity=FIDELITY,
                    inner_loop_settings=cave_settings(spec))
                run=optimize(svc,SearchConfig(method=method,optimizer_seed=seed,population_size=6))
                comparisons.append({"budget_usd":budget,"summary":run.summary(),
                    "progress":[asdict(p) for p in run.progress],"execution":"offline oracle-table lookups, no new physics"})
    _save_json(output/"searches.json",comparisons)
    end=runtime_provenance()
    if generating_sources!=cave_source_hashes():
        raise ValueError("source changed while cave experiment was executing")
    summary={"name":name,"spec":asdict(spec),"catalog_id":cat.catalog_id,"search_space_size":DesignSpace(cat).size,
        "oracle":oracle.summary(),"cells":cells,"physics_rollouts":evaluator.rollouts,
        "winner_reproduction_rollouts":len(winners),"execution_provenance":started,"execution_provenance_end":end,
        "generating_source_sha256":generating_sources,
        "algorithm_comparison":"offline, cold logical caches, equal unique table-query caps; no additional physics flights",
        "proof_scope":"Finite catalog and four shared behaviors trained on three observation seeds under raycast/point-mass model; no physical impossibility claim"}
    _save_json(output/"summary.json",summary)
    return summary


def plot_study(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from .cave_world import CaveWorld
    output=Path(output)
    summaries=json.loads((output/"summary.json").read_text())["cases"]
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for s in summaries:
        xs=[c["budget_usd"] for c in s["cells"]]; ys=[c["time_s"] or np.nan for c in s["cells"]]
        axes[0].plot(xs,ys,"o-",label=s["name"])
    axes[0].set(xlabel="Total hardware budget ($, estimated prices)",ylabel="Best training-mean time (s)",title="Task and environment change feasible hardware")
    axes[0].legend(fontsize=8)
    labels=[]; data=[]
    for s in summaries:
        for c in s["cells"]:
            labels.append(s["name"]+" / $"+str(int(c["budget_usd"])))
            data.append(c["feasible_designs"])
    axes[1].barh(labels[::-1],data[::-1],color="#187b87")
    axes[1].set(xlabel="Successful designs in declared catalog",title="Empty cells are retained")
    fig.suptitle("Cave co-design: four shared behaviors × three training seeds per admitted hardware design\nRaycast sensing + measured map + acceleration-limited flight; native verification separate",fontsize=11)
    fig.savefig(output/"task_budget.png",dpi=180); fig.savefig(output/"task_budget.svg"); plt.close(fig)
    for s in summaries:
        cell=next((c for c in reversed(s["cells"]) if c.get("flight")),None)
        if cell is None: continue
        artifact=json.loads((output/s["name"]/cell["flight"]).read_text())
        world=CaveWorld.generate(CaveSpec(**artifact["spec"]))
        traj=np.asarray(artifact["outcome"]["trajectory"])
        measured=np.asarray(artifact["outcome"]["map_cells"])
        fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
        for a,plane in zip(ax,("xy","xz")):
            if plane=="xy":
                image=world.solid[:,:,4].T; a.set(xlabel="x (m)",ylabel="y (m)"); x,y=traj[:,1],traj[:,2]; extent=(0,world.shape[0]*.35,0,world.shape[1]*.35)
            else:
                image=world.solid[:,11,:].T; a.set(xlabel="x (m)",ylabel="z (m)"); x,y=traj[:,1],traj[:,3]; extent=(0,world.shape[0]*.35,0,world.shape[2]*.35)
            a.imshow(image,origin="lower",extent=extent,cmap="Greys",vmin=0,vmax=1,alpha=.55)
            a.plot(x,y,color="#ea7b25",lw=2,label="sensor-planned executed path")
            a.scatter([x[0],x[-1]],[y[0],y[-1]],c=["#198a68","#b02e49"],zorder=4)
            a.set_aspect("equal"); a.legend(fontsize=7)
        frame,bundle,compute=decode_assembly(artifact["request"]["vehicle"]["components"]["frame_id"])
        fig.suptitle(f"{s['name']}: {bundle} / {compute} / {frame}\nTruth cross-sections shown for audit; planner received measured map only",fontsize=10)
        fig.savefig(output/s["name"]/"path.png",dpi=170); fig.savefig(output/s["name"]/"path.svg");plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("runs/cave_suite"));p.add_argument("--workers",type=int,default=3)
    p.add_argument("--full",action="store_true");p.add_argument("--plots",action="store_true")
    p.add_argument("--plot-only",action="store_true")
    args=p.parse_args()
    if args.plot_only: plot_study(args.output); return
    if not 1<=args.workers<=4: p.error("workers must be between 1 and 4")
    args.output.mkdir(parents=True,exist_ok=False)
    _save_json(args.output/"sensor_catalog.json",catalog_payload())
    _save_json(args.output/"hardware_catalog.json",study_catalog(args.full).to_dict())
    cases={"passage_dark":CaveSpec(),"vault_dark":CaveSpec(layout="vault"),
           "rescue_dark":CaveSpec(task="rescue",max_time_s=240.),
           "rescue_bright":CaveSpec(task="rescue",illumination_lux=100.,max_time_s=240.)}
    complete=[]; failures=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_case,name,spec,args.output/name,args.full):name for name,spec in cases.items()}
        for future in as_completed(futures):
            name=futures[future]
            try:
                complete.append(future.result()); print(name,"complete",flush=True)
            except Exception as exc:
                failures.append({"name":name,"error":repr(exc)}); print(name,"failed",repr(exc),flush=True)
            _save_json(args.output/"summary.json",{"cases":sorted(complete,key=lambda s:s["name"]),"failures":failures,"complete":len(complete)==len(cases)})
    if args.plots and complete: plot_study(args.output)
    if failures: raise RuntimeError("Cave suite incomplete; successful cells preserved in summary")


if __name__=="__main__":main()
