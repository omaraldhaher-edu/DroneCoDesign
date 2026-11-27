"""Standalone plots and a portable inspector for completed cave evidence."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import numpy as np


def generate_report(root):
    root=Path(root)
    summary=json.loads((root/"summary.json").read_text())
    if not summary["complete"]: raise ValueError("Cannot report an incomplete cave suite")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    colors={"exhaustive":"#295677","random":"#dd9633","evolutionary":"#278768"}
    for axis,case in zip(axes.flat,summary["cases"]):
        records=json.loads((root/case["name"]/"searches.json").read_text())
        for method,color in colors.items():
            rows=[r for r in records if r["budget_usd"]==1250. and r["summary"]["method"]==method]
            scores=[]
            for record in rows:
                values=[]
                for calls in range(1,13):
                    best=[p["best_objective"] for p in record["progress"] if p["backend_evaluations"]<=calls and p["best_objective"] is not None]
                    values.append(min(best) if best else np.nan)
                scores.append(values)
            data=np.asarray(scores)
            for index,values in enumerate(scores):
                axis.plot(range(1,13),values,color=color,alpha=.35,lw=1,label=method if index==0 else None)
            valid=np.all(np.isfinite(data),axis=0)
            means=np.array([np.nanmean(data[:,i]) if valid[i] else np.nan for i in range(12)])
            axis.plot(range(1,13),means,color=color,lw=2)
            if len(rows)>1:
                low=np.array([np.nanmin(data[:,i]) if valid[i] else np.nan for i in range(12)])
                high=np.array([np.nanmax(data[:,i]) if valid[i] else np.nan for i in range(12)])
                axis.fill_between(range(1,13),low,high,alpha=.12,color=color)
        oracle=next(c["time_s"] for c in case["cells"] if c["budget_usd"]==1250.)
        if oracle is not None: axis.axhline(oracle,color="#45414b",ls="--",lw=1,label="complete finite oracle")
        axis.set(title=case["name"],xlabel="Unique logical evaluator queries (cold cache)",ylabel="Best training-mean time (s)")
        axis.grid(alpha=.15); axis.legend(fontsize=7)
    fig.suptitle("Offline search on executed cave oracle tables — $1,250 constraint\nThin lines: individual seeds. Bold mean and shaded range only after all three find success. Missing curves mean no success; no extra physics billed.",fontsize=9)
    fig.savefig(root/"search_convergence.png",dpi=170);fig.savefig(root/"search_convergence.svg");plt.close(fig)
    from .cave_world import CaveWorld,CaveSpec
    frames=[]; boms=[]; practical=[]
    catalog=json.loads((root/"hardware_catalog.json").read_text())
    sensors=json.loads((root/"sensor_catalog.json").read_text())
    for case in summary["cases"]:
        from .evaluation import Trial
        with gzip.open(root/case["name"]/"trials.jsonl.gz","rt") as handle:
            trials=[Trial.from_dict(json.loads(line)) for line in handle]
        for cell in case["cells"]:
            if cell["time_s"] is None: continue
            near=[t for t in trials if t.feasible and t.vehicle.cost_usd<=cell["budget_usd"]
                  and t.objective_value("time_s")<=cell["time_s"]+.020]
            choice=min(near,key=lambda t:(t.vehicle.cost_usd,t.objective_value("energy_wh"),t.objective_value("time_s"),t.candidate.to_json()))
            practical.append({"case":case["name"],"budget_usd":cell["budget_usd"],"tolerance_s":.020,
                "near_best_count":len(near),"oracle_selected_candidate":cell["best_candidate"],
                "lowest_cost_near_best_candidate":choice.candidate.to_dict(),"cost_usd":choice.vehicle.cost_usd,
                "training_mean_time_s":choice.objective_value("time_s"),"time_penalty_s":choice.objective_value("time_s")-cell["time_s"],
                "training_mean_energy_wh":choice.objective_value("energy_wh"),
                "matches_native_verified_selection":choice.candidate.to_dict()==cell["best_candidate"]})
        used=set()
        for cell in case["cells"]:
            if not cell.get("flight") or cell["flight"] in used: continue
            used.add(cell["flight"])
            art=json.loads((root/case["name"]/cell["flight"]).read_text())
            world=CaveWorld.generate(CaveSpec(**art["spec"]))
            vehicle=art["request"]["vehicle"]; chosen=vehicle["components"]
            frame,bundle,compute=chosen["frame_id"].split("~")
            assembly=catalog["frames"][chosen["frame_id"]]; sensor=sensors["bundles"][bundle]; cpu=sensors["compute"][compute]
            pair=catalog["propulsion_pairs"][chosen["propulsion_pair_id"]];battery=catalog["batteries"][chosen["battery_id"]]
            parts=[{"id":chosen["propulsion_pair_id"],"quantity":4,"mass_kg":4*pair["unit_mass_kg"],"cost_usd":4*pair["unit_cost_usd"]},
                {"id":chosen["battery_id"],"quantity":1,"mass_kg":battery["mass_kg"],"cost_usd":battery["cost_usd"]},
                {"id":frame,"quantity":1,"mass_kg":assembly["mass_kg"]-sensor["mass_kg"]-cpu["mass_kg"],
                 "cost_usd":assembly["cost_usd"]-sensor["cost_usd"]-cpu["cost_usd"]},
                {"id":bundle,"quantity":1,"mass_kg":sensor["mass_kg"],"cost_usd":sensor["cost_usd"],"power_w":sensor["power_w"]},
                {"id":compute,"quantity":1,"mass_kg":cpu["mass_kg"],"cost_usd":cpu["cost_usd"],"power_w":cpu["power_w"]},
                {"id":"fixed_avionics","quantity":1,"mass_kg":vehicle["avionics_mass_kg"],
                 "cost_usd":vehicle["cost_breakdown_usd"]["fixed_avionics"],"power_w":vehicle["avionics_power_w"]}]
            if abs(sum(p["mass_kg"] for p in parts)-vehicle["total_mass_kg"])>1e-9 or abs(sum(p["cost_usd"] for p in parts)-cell["cost_usd"])>1e-9:
                raise ValueError("Decoded assembly BOM does not reconcile")
            boms.append({"case":case["name"],"first_selected_budget_usd":cell["budget_usd"],"candidate":chosen,"parts":parts,
                         "total_mass_kg":vehicle["total_mass_kg"],"total_cost_usd":cell["cost_usd"]})
            frames.append({"name":case["name"]+" / from $"+str(int(cell["budget_usd"])),"artifact":art,
                           "truth":world.solid.astype(int).tolist(),"cell":cell})
    payload=json.dumps(frames,separators=(",",":"),allow_nan=False).replace("</","<\\/")
    html=_HTML.replace("__EVIDENCE__",payload)
    (root/"inspector.html").write_text(html)
    (root/"boms.json").write_text(json.dumps(boms,indent=2,sort_keys=True)+"\n")
    (root/"practical_choices.json").write_text(json.dumps(practical,indent=2,sort_keys=True)+"\n")
    return {"inspector_cases":len(frames),"physics_rollouts":sum(c["physics_rollouts"] for c in summary["cases"])}


_HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Task2Drone · Cave evidence inspector</title>
<style>
:root{color-scheme:dark;font-family:system-ui,sans-serif;background:#09151e;color:#edf3f5}body{margin:0;padding:28px;max-width:1400px;margin:auto}h1{font-size:30px;margin:4px 0}p{color:#a9bac8;max-width:950px;line-height:1.5}header{display:flex;justify-content:space-between;align-items:start;gap:20px}.tag{color:#8ee6ca;font-size:12px;letter-spacing:2px}main{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:22px;margin-top:22px}.panel{background:#102430;border:1px solid #27404c;border-radius:14px;padding:18px}canvas{width:100%;height:auto;background:#08131b;border-radius:10px}select,button{padding:9px;border:1px solid #49616b;border-radius:7px;background:#17333f;color:#edf3f5}select{max-width:100%}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:12px 0}input[type=range]{width:100%;accent-color:#f8a75a}label{font-size:13px;color:#c8d6de}.stats{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:14px 0}.stat{border-top:1px solid #36505b;padding-top:10px}.value{font-size:24px;font-weight:600}.small{font-size:12px;color:#a9bac8;line-height:1.5}#bom{overflow-wrap:anywhere;font-size:13px;line-height:1.7}summary{cursor:pointer}pre{font-size:11px;white-space:pre-wrap;max-height:300px;overflow:auto}.legend{color:#d8e5eb;font-size:12px}.dot{display:inline-block;width:9px;height:9px;margin:0 5px 0 15px;border-radius:50%}a{color:#8ee6ca}@media(max-width:850px){main{grid-template-columns:1fr}body{padding:16px}header{display:block}}
</style>
<header><div><div class="tag">TASK2DRONE / UNKNOWN CAVE</div><h1>Hardware changes what the drone can see.</h1><p>Inspect completed navigation and search missions, the final measured map, and the path produced by online planning. These are simulation results with explicit sensing and localization approximations.</p></div><select id="case" aria-label="Experiment"></select></header>
<main><section class="panel"><div class="controls"><button id="play">Play path</button><label>View <select id="view"><option value="xy">Top / x–y</option><option value="xz">Side / x–z</option></select></label><label>Layer <select id="layer"><option value="measured">Final measured map</option><option value="truth">Truth cross-section (audit)</option></select></label><label>Slice <input id="slice" type="number" min="0" value="4" style="width:45px"></label></div><canvas id="canvas" width="1000" height="600" aria-label="Cave map and executed path"></canvas><input id="time" type="range" min="0" max="1000" value="1000" aria-label="Flight time"><div id="clock" class="small"></div><div class="legend"><span class="dot" style="background:#faac5c"></span>Executed path <span class="dot" style="background:#83e1c1"></span>Entry <span class="dot" style="background:#ed7895"></span>Current drone <span class="dot" style="background:#5e9f9a"></span>Measured free space</div><p class="small">The map layer is the final accumulated map, not a reconstruction of map availability at each replay time. The path is a seed-zero reproduction from the acceleration-limited model; training means aggregate three seeds. Native rigid-body verification and cutaway MP4s are separate artifacts in the experiment folders.</p></section>
<aside class="panel"><div class="tag">SELECTED ASSEMBLY</div><div class="stats" id="stats"></div><div id="bom"></div><p id="task" class="small"></p><details><summary>Model and observation boundary</summary><p class="small">Planner uses range-derived occupancy, estimated pose, and mission goals or frontier/thermal-bearing observations. Ground-truth geometry drives acquisition and collision scoring only. Active depth retains illumination independence; thermal recognition and image size are idealized. Pose is a noisy velocity-integration surrogate, not SLAM. Mounted pods and compute add mass, electrical draw and estimated cost.</p></details><details><summary>Saved request</summary><pre id="request"></pre></details><p class="small">Use the raw requests, failure records and catalog sources beside this file. Empty budget/task cells remain in summary.json and the scientific figures.</p></aside></main>
<script id="data" type="application/json">__EVIDENCE__</script><script>
const all=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id),ctx=$('canvas').getContext('2d');let selected=0,playing=false,last=0;
all.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.name;$('case').appendChild(o)});
function draw(){const d=all[selected],a=d.artifact,o=a.outcome,tr=o.trajectory,t=Number($('time').value)/1000*o.time_s,top=$('view').value==='xy',map=$('layer').value==='truth'?d.truth:o.map_cells,nx=map.length,ny=top?map[0].length:map[0][0].length,slice=Math.max(0,Math.trunc(Number($('slice').value)||0)),scale=Math.min(940/nx,520/ny),ox=(1000-nx*scale)/2,oy=(600-ny*scale)/2;ctx.clearRect(0,0,1000,600);ctx.fillStyle='#08131b';ctx.fillRect(0,0,1000,600);for(let x=0;x<nx;x++)for(let y=0;y<ny;y++){let v=top?(map[x][y][Math.min(slice,map[0][0].length-1)]):(map[x][Math.min(slice,map[0].length-1)][y]);ctx.fillStyle=$('layer').value==='truth'?(v?'#3c505c':'#142b36'):(v===1?'#7a9299':v===0?'#295e61':'#0c1a24');ctx.fillRect(ox+x*scale,oy+(ny-1-y)*scale,scale+.3,scale+.3)}const project=p=>[ox+p[1]/.35*scale,oy+ny*scale-p[top?2:3]/.35*scale];ctx.beginPath();ctx.strokeStyle='#faac5c';ctx.lineWidth=3;let current=tr[0];tr.forEach((p,i)=>{if(p[0]<=t){let q=project(p);i?ctx.lineTo(...q):ctx.moveTo(...q);current=p}});ctx.stroke();for(const [p,color] of [[tr[0],'#83e1c1'],[current,'#ed7895']]){const q=project(p);ctx.beginPath();ctx.arc(...q,7,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='#ffffff';ctx.lineWidth=1;ctx.stroke()}$('clock').textContent=`${t.toFixed(1)} / ${o.time_s.toFixed(1)} s · ${o.scans} acquisition updates · ${o.range_points.toLocaleString()} valid modeled range samples · ${o.observed_voxels.toLocaleString()} observed voxels`}
function change(){const d=all[selected],a=d.artifact,v=a.request.vehicle,c=v.components,assembly=c.frame_id.split('~');$('stats').innerHTML=[['Replay time',a.outcome.time_s.toFixed(1)+' s'],['Training mean',(a.training_aggregate?.time_s??a.outcome.time_s).toFixed(1)+' s'],['Energy',a.outcome.energy_wh.toFixed(2)+' Wh'],['Cost','$'+d.cell.cost_usd.toFixed(0)],['Mass',(v.total_mass_kg*1000).toFixed(0)+' g']].map(([k,v])=>`<div class="stat"><div class="small">${k}</div><div class="value">${v}</div></div>`).join('');$('bom').textContent=`Motor/prop: ${c.propulsion_pair_id}\nBattery: ${c.battery_id}\nFrame: ${assembly[0]}\nSensing: ${assembly[1]}\nCompute: ${assembly[2]}`;$('bom').style.whiteSpace='pre-line';$('task').textContent=`${a.spec.task} · ${a.spec.layout} · ${a.spec.illumination_lux} lux · ${a.behavior.cruise_m_s} m/s / ${a.behavior.scan_strategy}. Target found: ${a.outcome.target_found?'yes':'no / not required'}.`;$('request').textContent=JSON.stringify(a.request,null,2);$('slice').max=$('view').value==='xy'?13:23;draw()}
$('case').onchange=()=>{selected=Number($('case').value);playing=false;$('time').value=1000;change()};['view','layer','slice'].forEach(id=>$(id).onchange=()=>{if(id==='view')$('slice').value=$('view').value==='xy'?4:11;draw()});$('time').oninput=draw;$('play').onclick=()=>{playing=!playing;if(playing&&Number($('time').value)>=1000)$('time').value=0;$('play').textContent=playing?'Pause':'Play path'};function animate(now){if(playing){const dt=Math.min(100,now-last);$('time').value=Math.min(1000,Number($('time').value)+dt*.07);draw();if(Number($('time').value)>=1000){playing=false;$('play').textContent='Play path'}}last=now;requestAnimationFrame(animate)}if(all.length){change();requestAnimationFrame(animate)}
</script></html>'''


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);a=p.parse_args()
    print(json.dumps(generate_report(a.root),indent=2))


if __name__=="__main__":main()
