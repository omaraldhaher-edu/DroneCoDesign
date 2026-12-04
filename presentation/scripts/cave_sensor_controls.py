"""Matched nominal sensor ablation on the frozen evolutionary shaft winner."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from task2drone.cave_evolution import fit_sensors
from task2drone.cave_live import LiveBehavior, fly
from task2drone.cave_live_study import CASES

OUT = Path("runs/cave_sensor_comparison")


def run(job):
    case, bundle, winner, out = job
    spec = CASES[case]
    _, vehicle = fit_sensors(winner["genome"]["arm_m"], bundle, spec)
    outcome = fly(vehicle, spec, LiveBehavior(**winner["behavior"]), 0, record=True)
    # The direct nonthermal run illustrates the same recognition rule which
    # disqualifies these designs during the catalog study's preflight screen.
    obs = outcome.pop("observations")
    for key in ("map_cells", "planned"):
        outcome.pop(key)
    outcome["bearings"] = [s["time_s"] for s in obs if s["bearing"] is not None]
    outcome["confirmations"] = [s["time_s"] for s in obs if s["confirmed"]]
    data = {
        "case": case,
        "bundle": bundle,
        "spec": asdict(spec),
        "vehicle": vehicle.to_dict(),
        "cost": vehicle.cost_usd,
        "behavior": winner["behavior"],
        "replay": outcome,
    }
    with gzip.open(out / f"{case}_{bundle}.json.gz", "wt") as file:
        json.dump(data, file, allow_nan=False)
    print(
        case,
        bundle,
        round(vehicle.cost_usd),
        outcome["time_s"],
        outcome["depth_m"],
        outcome["failure_code"],
        [(v["phase"], round(v["time_s"], 1)) for v in outcome["events"]],
        len(outcome["bearings"]),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study", type=Path, default=Path("results/presentation_caves/study")
    )
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    s = json.loads((args.study / "summary.json").read_text())
    with gzip.open(args.study / "candidates.json.gz", "rt") as file:
        winner = next(x for x in json.load(file) if x["id"] == s["winner_id"])
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(
            pool.map(
                run,
                [
                    (c, b, winner, args.output)
                    for c in ("branch_dark", "shaft_dark")
                    for b in (
                        "lidar_2d",
                        "lidar_2d_thermal",
                        "depth_thermal",
                        "lidar_3d_thermal",
                    )
                ],
            )
        )
