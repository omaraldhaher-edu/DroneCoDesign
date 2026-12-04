"""Enumerate hardware once per course and compare nested reference-pace grids."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .adapters.mujoco import BACKEND, FIDELITY, NATIVE_FAILURES, RaceSettings, flight_screen, race_mission, run_flight
from .bench import bench_catalog
from .catalog import BuildError, build_vehicle
from .feasibility import screen
from .models import EvaluationRequest
from .search import DesignSpace


ORIGINAL = (4, 6, 8, 10, 12)
PACES = sorted(set(ORIGINAL) | {i / 4 for i in range(14, 27)})
COURSES = [
    ("Open", "open_figure8_v1", 0),
    ("Technical", "technical_figure8_v1", 0),
    ("Restricted", "restricted_figure8_v1", 0),
    ("Restricted + 300 g", "restricted_figure8_v1", .3),
]


def fly(job):
    course, request, pace = job
    outcome = run_flight(request, pace)
    return dict(course=course, **request.vehicle.components.to_dict(),
                cost_usd=round(request.vehicle.cost_usd, 2), **outcome.to_dict())


def run(output, workers):
    catalog = bench_catalog()
    space = DesignSpace(catalog)
    jobs, excluded = [], []
    for label, environment, payload in COURSES:
        mission = race_mission(environment_id=environment, payload_mass_kg=payload, max_cost_usd=300.)
        for index in range(space.size):
            candidate = space.candidate(index)
            try:
                vehicle = build_vehicle(candidate, mission, catalog)
            except BuildError as exc:
                excluded.append([label, candidate.to_dict(), exc.code])
                continue
            request = EvaluationRequest(vehicle, mission, 0, BACKEND, FIDELITY, RaceSettings(4., 12., 2.).to_dict())
            rejection = screen(request) or flight_screen(request)
            if rejection:
                excluded.append([label, candidate.to_dict(), rejection.failure_code])
                continue
            jobs.extend((label, request, pace) for pace in PACES)
    output.mkdir(parents=True, exist_ok=False)
    (output / "excluded.json").write_text(json.dumps(excluded, indent=2))
    print(f"{len(jobs)} flights, {len(PACES)} paces per eligible build/course", flush=True)
    rows = []
    with (output / "flights.jsonl").open("x") as stream, ProcessPoolExecutor(workers) as pool:
        for row in pool.map(fly, jobs):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % 100 == 0:
                stream.flush()
                print(f"{len(rows)}/{len(jobs)}", flush=True)
    if any(r["failure_code"] in NATIVE_FAILURES | {"ROLLOUT_TIMEOUT"} for r in rows):
        raise ValueError("Unresolved simulator outcome")
    winners = []
    for label, _, _ in COURSES:
        for cap in (210, 240, 300):
            for grid, paces in (("original", ORIGINAL), ("expanded", PACES)):
                eligible = [r for r in rows if r["course"] == label and r["cost_usd"] <= cap
                            and r["reference_lap_time_s"] in paces and r["success"]]
                best = min(eligible, key=lambda r: r["lap_time_s"])
                winners.append(dict(course=label, cap=cap, grid=grid, **{k: best[k] for k in
                    ("cost_usd", "lap_time_s", "reference_lap_time_s", "propulsion_pair_id", "battery_id", "frame_id")}))
    with (output / "winners.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=winners[0].keys())
        writer.writeheader()
        writer.writerows(winners)
    plot_budget_comparison(output)


def plot_budget_comparison(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    with (root / 'winners.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({'svg.fonttype':'none','font.size':11})
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    fig.subplots_adjust(left=.085,right=.97,top=.83,bottom=.13,hspace=.82,wspace=.26)
    fig.text(.055,.95,'How much speed does a larger parts budget buy?',fontsize=22,weight='bold')
    fig.text(.055,.90,'Same hardware catalog and fixed controller gains. Each point shows the fastest finished lap permitted by its budget.',fontsize=11)
    for ax,course in zip(axes.flat,dict.fromkeys(r['course'] for r in rows)):
        fine=[r for r in rows if r['grid']=='expanded' and r['course']==course]
        coarse=[r for r in rows if r['grid']=='original' and r['course']==course]
        caps=[int(r['cap']) for r in fine]
        ax.plot(caps,[float(r['lap_time_s']) for r in coarse],'o--',color='#9b6542',mfc='white',ms=8,label='Original 5 paces')
        ax.plot(caps,[float(r['lap_time_s']) for r in fine],'o-',color='#116960',ms=5,label='Expanded 16 paces')
        for x,r in zip(caps,fine):
            ax.annotate(f"{float(r['lap_time_s']):.3f} s",(x,float(r['lap_time_s'])),xytext=(0,-16),ha='center',textcoords='offset points',fontsize=10,color='#104e48')
        ax.set_xticks(caps,[f"${x} cap\n${float(r['cost_usd']):.2f} cost" for x,r in zip(caps,fine)])
        ax.set(xlim=(196,315),ylim=(2.8,11.2),yticks=[4,6,8,10],xlabel='Budget cap and winning build cost (USD)',ylabel='Measured lap time (s)')
        ax.set_title(course,loc='left',fontweight='bold')
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.006),ncol=2,frameon=False)
    for ext in ('png','svg'): fig.savefig(root/f'budget_comparison.{ext}',dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.output, args.workers)
