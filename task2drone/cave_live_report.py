"""Archive and visualize the flight that the live evaluator actually flew."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import gzip
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

from .adapters.mujoco import ensure_runtime
from .catalog import build_vehicle
from .cave import cave_catalog, cave_mission, decode_assembly
from .cave_live import LiveBehavior, LiveSpec, fly, generate_cave, native_xml
from .cave_live_study import CASES
from .models import CandidateDesign


def pick_trace(folder, case, budget, split):
    summary = json.loads((folder/f"{case}.json").read_text())
    row = next(b for b in summary["budgets"] if b["budget_usd"] == budget)
    if row["winner"] is None:
        raise ValueError("this budget has no feasible training winner")
    winner = row["winner"]
    trace_run = (0,0)
    expected = None
    if split == "reserved":
        options = summary["reserved"][str(winner["index"])]
        expected = next((a for a in options if a["success"]), options[0])
        trace_run = (expected["layout_seed"],expected["observation_seed"])
    else:
        with gzip.open(folder/"trials.jsonl.gz","rt") as trials:
            for line in trials:
                name, idx, trial = json.loads(line)
                if name == case and idx == winner["index"]:
                    behaviors = json.loads(trial["results"][0]["diagnostics"]["behavior_trials"])
                    expected = next(b["runs"][0] for b in behaviors if b["behavior"]==winner["behavior"])
                    break
    spec = replace(CASES[case], seed=trace_run[0])
    candidate = CandidateDesign.from_dict(winner["candidate"])
    behavior = LiveBehavior(**winner["behavior"])
    vehicle = build_vehicle(candidate, cave_mission(spec,budget_usd=budget), cave_catalog())
    outcome = fly(vehicle,spec,behavior,trace_run[1],record=True)
    if expected is None or any(expected[k]!=outcome[k] for k in ("success","time_s","energy_wh","plans","contact")):
        raise ValueError("recorded flight does not reproduce the archived outcome")
    return {"format":"cave-live-flight-v1","spec":asdict(spec),"candidate":candidate.to_dict(),
            "observation_seed":trace_run[1],"behavior":asdict(behavior),"split":split,"case":case,
            "budget_usd":budget,"outcome":outcome}


def route_figure(trace, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    outcome = trace["outcome"]
    world = generate_cave(LiveSpec(**trace["spec"]))
    samples = np.asarray(outcome["trajectory"])
    actual, reference = samples[:,1:4], samples[:,11:14]
    r = world.resolution
    fig, axes = plt.subplots(1,2,figsize=(11.6,4.9),layout="constrained")
    for ax,axis,title,projection in (
        (axes[0],1,"Top view",np.any(~world.solid,axis=2)),
        (axes[1],2,"Depth profile",np.any(~world.solid,axis=1)),
    ):
        ax.imshow(projection.T,origin="lower",extent=(0,projection.shape[0]*r,0,projection.shape[1]*r),
                  cmap=matplotlib.colors.ListedColormap(["#eef2f6","#d2e2eb"]),interpolation="nearest")
        ax.plot(reference[:,0],reference[:,axis],color="#efba66",ls="--",lw=2.5,zorder=3)
        ax.plot(actual[:,0],actual[:,axis],color="#007a88",lw=1.5,zorder=4)
        ax.scatter(*world.start[[0,axis]],c="#30704f",s=64,marker="o",edgecolor="white",zorder=5)
        ax.scatter(*world.target[[0,axis]],c="#b14413",s=89,marker="*",edgecolor="white",zorder=5)
        ax.set(xlabel="x (m)",ylabel=("y (m)" if axis==1 else "Altitude (m)"),title=title)
        ax.set_aspect("equal",adjustable="box")
        ax.spines[["top","right"]].set_visible(False)
        ax.set_xlim(.35,16.)
    legend = [
        Line2D([0],[0],color="#007a88",label="Native flight"),
        Line2D([0],[0],color="#efba66",ls="--",label="Commanded continuous route"),
        Line2D([0],[0],marker="o",color="none",markerfacecolor="#30704f",label="Entry"),
        Line2D([0],[0],marker="*",color="none",markerfacecolor="#b14413",label="Inspection marker"),
    ]
    fig.legend(handles=legend,loc="outside lower center",ncols=4,frameon=False)
    fig.suptitle(f"Live cave inspection  ·  {outcome['time_s']:.1f} s  ·  {outcome['depth_m']:.2f} m descent",
                 fontweight="bold",fontsize=16)
    fig.savefig(path,dpi=190,facecolor="white")
    plt.close(fig)


def comparison_figure(summaries, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1,len(summaries),figsize=(4.35*len(summaries),4.6),squeeze=False,layout="constrained")
    for summary, ax in zip(summaries,axes[0]):
        rows = summary["budgets"]
        valid = [r for r in rows if r["winner"] is not None]
        ax.plot([r["budget_usd"] for r in valid],[r["winner"]["time_s"] for r in valid],
                "o-",color="#007a88",lw=2.4)
        for r in rows:
            x,w = r["budget_usd"],r["winner"]
            if w:
                held=summary["reserved"][str(w["index"])]
                ax.annotate(f"{sum(f['success'] for f in held)}/{len(held)} reserved",
                            (x,w["time_s"]),xytext=(0,10),textcoords="offset points",
                            ha="center",fontsize=8)
            else:
                ax.scatter(x,0,marker="x",c="#a4503a",clip_on=False)
        ax.set(title=summary["case"].replace("_"," ").title(),xlabel="Cost cap (USD)")
        ax.set_xticks([r["budget_usd"] for r in rows])
        ax.set_ylim(0,max((r["winner"]["time_s"] for r in valid),default=35)*1.24)
        ax.set_xlim(330,1740)
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[0,0].set_ylabel("Mean training mission time (s)")
    fig.suptitle("Native cave co-design across mission and cost",fontsize=15,fontweight="bold")
    fig.legend(handles=[Line2D([0],[0],color="#007a88",marker="o",label="Fastest build with 2/2 training finishes"),
                        Line2D([0],[0],color="#a4503a",marker="x",ls="none",label="No feasible build")],
               loc="outside lower center",ncols=2,frameon=False)
    fig.savefig(path,dpi=180,facecolor="white")
    plt.close(fig)


def render(trace, path, *, fps=16, clip=None):
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL","egl")
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    mj = ensure_runtime()
    spec = LiveSpec(**trace["spec"])
    world = generate_cave(spec)
    candidate = CandidateDesign.from_dict(trace["candidate"])
    vehicle = build_vehicle(candidate,cave_mission(spec,budget_usd=trace["budget_usd"]),cave_catalog())
    xml = ET.fromstring(native_xml(vehicle,world))
    body = xml.find("./worldbody/body[@name='quad']")
    # Visualization light only. The recognition model still uses the pinned lux.
    ET.SubElement(body,"light",name="view_lamp",pos=".10 0 .03",dir="1 0 0",
                  directional="false",castshadow="false",cutoff="53",diffuse=".65 .72 .85")
    model = mj.MjModel.from_xml_string(ET.tostring(xml,encoding="unicode"))
    data = mj.MjData(model)
    states = np.array(trace["outcome"]["trajectory"])
    scans = trace["outcome"]["observations"]
    scan_times = np.array([o["time_s"] for o in scans])
    hits = [np.asarray(o["rays"])[np.asarray(o["valid"]) & np.asarray(o["hit"])]
            *np.asarray(o["ranges_m"])[np.asarray(o["valid"]) & np.asarray(o["hit"]),None] for o in scans]
    transform = np.empty(9)
    body_font = ImageFont.load_default(size=15)
    small_font = ImageFont.load_default(size=12)
    heading_font = ImageFont.load_default(size=22)
    duration = states[-1,0]
    start, stop = (0.,duration) if clip is None else (max(0.,clip[0]),min(duration,clip[1]))
    t_values = np.arange(start,stop+1e-8,1/fps)
    path = Path(path)
    take_snapshot = min(stop-.1,max(start, .43*duration))
    snapshot = False
    scene_option = mj.MjvOption()
    scene_option.geomgroup[3] = 1
    scene_option.geomgroup[5] = 1
    with mj.Renderer(model,height=384,width=608) as view:
        with imageio.get_writer(path,fps=fps,codec="libx264",quality=8,macro_block_size=8) as writer:
            for t in t_values:
                i = int(np.clip(np.searchsorted(states[:,0],t)-1,0,len(states)-2))
                a,b = states[i:i+2]
                u = min(1.,max(0.,(t-a[0])/max(b[0]-a[0],1e-9)))
                pose=a[1:8]*(1-u)+b[1:8]*u
                pose[3:] /= np.linalg.norm(pose[3:])
                data.qpos[:] = pose
                mj.mj_forward(model,data)
                view.update_scene(data,camera="cave_fpv",scene_option=scene_option)
                frame = Image.new("RGB",(1024,512), "#101a2a")
                frame.paste(Image.fromarray(view.render()),(14,79))
                draw = ImageDraw.Draw(frame)
                draw.text((16,13),"Live MuJoCo cave inspection",font=heading_font,fill="#f3f8ff")
                draw.text((16,44),"Body camera with visualization light",font=body_font,fill="#c2d3e6")
                draw.text((645,44),"Onboard range returns",font=body_font,fill="#c2d3e6")
                draw.rectangle((638,79,1009,463),fill="#0c1420",outline="#35475e")
                origin = (824,288)
                for radius in (1.,2.,3.,4.,5.,6.):
                    pixels = radius*27
                    draw.ellipse((origin[0]-pixels,origin[1]-pixels,origin[0]+pixels,origin[1]+pixels),
                                 outline="#24344a")
                draw.line((824,108,824,440),fill="#263b53")
                draw.line((658,288,990,288),fill="#263b53")
                draw.polygon([(824,279),(819,294),(829,294)],fill="#f1f8ff")
                j = np.searchsorted(scan_times,t,side="right")-1
                if j >= 0:
                    draw.text((651,92),f"Latest capture {scans[j]['capture_time_s']:.2f} s",font=small_font,fill="#c2d3e6")
                    mj.mju_quat2Mat(transform,pose[3:])
                    forward = transform.reshape(3,3)[:2,0]
                    yaw = math.atan2(forward[1],forward[0])
                    c,s = math.cos(yaw),math.sin(yaw)
                    estimate=a[8:11]*(1-u)+b[8:11]*u
                    points = hits[j]+np.asarray(scans[j]["origin"])-estimate
                    for x,y,z in points:
                        px=824-27*(-s*x+c*y); py=288-27*(c*x+s*y)
                        if 642<px<1004 and 84<py<456:
                            color = "#76d9e2" if abs(z)<.45 else "#5694ba" if z<0 else "#e5ac6c"
                            draw.ellipse((px-1.8,py-1.8,px+1.8,py+1.8),fill=color)
                    if scans[j]["confirmed"]:
                        draw.text((650,112),"Marker confirmed by imager",font=small_font,fill="#ffbe71")
                draw.text((649,436),"1 m rings   ·   forward up   ·   color by elevation",
                          font=small_font,fill="#9cb2ca")
                phase = "RETURN" if any(e["phase"]=="confirmed_target" and e["time_s"]<=t
                                        for e in trace["outcome"]["events"]) else "EXPLORE"
                draw.text((16,479),f"{phase}     {t:05.1f} s     altitude {pose[2]:.2f} m",
                          font=body_font,fill="#aee3e7")
                draw.text((630,479),f"{decode_assembly(candidate.frame_id)[1].replace('_',' ')}   ·   actual simulated measurements",
                          font=small_font,fill="#9cb2ca")
                writer.append_data(np.asarray(frame))
                if not snapshot and t>=take_snapshot:
                    frame.save(path.with_suffix(".png"))
                    snapshot = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("--case", choices=CASES, default="shaft_dark")
    parser.add_argument("--budget",type=float,default=1250.)
    parser.add_argument("--split",choices=("training","reserved"),default="training")
    parser.add_argument("--video",action="store_true")
    parser.add_argument("--render-trace",type=Path,help="Render an already archived flight")
    args=parser.parse_args()
    name=f"{args.case}_{int(args.budget)}_{args.split}"
    if args.render_trace:
        with gzip.open(args.render_trace,"rt") as stream:
            trace=json.load(stream)
        render(trace,args.render_trace.with_suffix("").with_suffix(".mp4"))
        return
    summary=json.loads((args.study/"summary.json").read_text())
    comparison_figure(summary["cases"],args.study/"budget_results.png")
    trace=pick_trace(args.study,args.case,args.budget,args.split)
    with gzip.open(args.study/f"{name}.json.gz","wt",compresslevel=5) as stream:
        json.dump(trace,stream,allow_nan=False)
    route_figure(trace,args.study/f"{name}_route.png")
    if args.video:
        render(trace,args.study/f"{name}.mp4")


if __name__ == "__main__":
    main()
