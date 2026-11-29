"""Plot paired native cave execution evidence without running new physics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .cave_path_study import digest


def report(root):
    root=Path(root);manifest=json.loads((root/"manifest.json").read_text())
    if not manifest["complete"] or not manifest["legacy_control"]["matches_archive"]:
        raise ValueError("Comparison is incomplete or legacy control differs")
    rows=sorted(manifest["runs"],key=lambda r:r["name"])
    for row in rows:
        for path,sha in ((Path(row["legacy_result"]),row["legacy_sha256"]),
                         (root/row["smooth_result"],row["smooth_sha256"]),
                         (Path(row["winner_artifact"]),row["winner_sha256"])):
            if digest(path)!=sha:raise ValueError(f"Input changed: {path}")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "savefig.facecolor":"white"})
    colors=("#7c8799","#008b9a");y=np.arange(len(rows));h=.35
    fig,axes=plt.subplots(1,2,figsize=(12,5.4),sharey=True,layout="constrained")
    for ax,key,title,unit in zip(axes,("time_s","energy_wh"),("Actual native flight time","Estimated electrical energy"),("Seconds","Wh")):
        for off,mode,color,label in ((-h/2,"legacy",colors[0],"Full stops · 0.5 m/s cap"),
                                     (h/2,"smooth",colors[1],"Continuous · 0.9 m/s cap")):
            vals=[r[mode][key] if r[mode]["success"] else np.nan for r in rows]
            bars=ax.barh(y+off,vals,h,color=color,label=label)
            labels=[("%.1f" if key=="time_s" else "%.2f")%v if np.isfinite(v) else "" for v in vals]
            ax.bar_label(bars,labels=labels,padding=3,fontsize=8)
            for i,row in enumerate(rows):
                if not row[mode]["success"]:
                    ax.text(.03,y[i]+off,"Failed: "+str(row[mode].get("failure_code","unknown")),
                            transform=ax.get_yaxis_transform(),color="#a13c31",fontsize=8,va="center")
        ax.set_title(title,loc="left",weight="bold");ax.set_xlabel(unit)
        ax.set_xlim(0,max(r["legacy"][key] for r in rows)*1.16)
        ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
    labels=[r["name"].replace("_dark_"," dark · $").replace("_bright_"," bright · $").replace("_"," ") for r in rows]
    axes[0].set_yticks(y,labels);axes[0].invert_yaxis();axes[0].legend(loc="lower right",frameon=False,fontsize=8)
    fig.suptitle("Cave execution improvement · same 9 saved routes and hardware",fontsize=15,weight="bold")
    fig.supxlabel("Native state feedback; all rock retained. Shape and timing change together; sensor-policy rankings remain archived.",fontsize=9)
    for suffix in ("png","svg"):fig.savefig(root/f"time_energy.{suffix}",dpi=180)
    plt.close(fig)
    row=next(r for r in rows if r["name"]=="rescue_dark_1250")
    old=json.loads(Path(row["legacy_result"]).read_text());new=json.loads((root/row["smooth_result"]).read_text())
    route=json.loads(Path(row["winner_artifact"]).read_text())["outcome"]["estimated_trajectory"]
    route=np.asarray(route)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained",gridspec_kw={"width_ratios":[1,1.5]})
    ax=axes[0];ax.plot(route[:,1],route[:,2],"o--",color=colors[0],markersize=3,lw=1,label="Original grid route")
    for data,color,label in ((new,colors[1],"New native flight"),):
        points=np.asarray(data["trajectory"])
        if len(points):ax.plot(points[:,1],points[:,2],color=color,lw=2,label=label if data["success"] else "Failed partial flight")
    ax.scatter(route[0,1],route[0,2],c="#14834e",s=65,zorder=4,label="Entry / return")
    ax.set(xlabel="x (m)",ylabel="y (m)",title="Dark search + return · $1,250");ax.set_aspect("equal");ax.legend(fontsize=8,frameon=False)
    ax=axes[1]
    for data,color,label in ((old,colors[0],"Before"),(new,colors[1],"After")):
        samples=np.asarray(data["trajectory"])
        status=f"{label}: {data['time_s']:.1f} s" if data["success"] else f"{label} failed: {data['failure_code']}"
        if len(samples):
            speed=np.linalg.norm(samples[:,8:11],axis=1)
            ax.plot(samples[:,0],speed,color=color,lw=1.4,label=status)
        if not data["success"]:ax.text(.03,.9,status,transform=ax.transAxes,color="#a13c31")
    ax.axhline(.1,color="#d29950",ls=":",lw=1,label="Slow-motion threshold")
    ax.set(xlabel="Native time (s)",ylabel="Actual native speed (m/s)",title="Full stops removed; inspection / turnaround retained")
    ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=9)
    fig.suptitle("Route geometry and actual flight motion",fontsize=15,weight="bold")
    fig.supxlabel("Measured-map route refinement followed in MuJoCo; not online native sensor feedback.",fontsize=9)
    for suffix in ("png","svg"):fig.savefig(root/f"route_speed.{suffix}",dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("root",type=Path)
    report(parser.parse_args().root)
    return 0


if __name__=="__main__":raise SystemExit(main())
