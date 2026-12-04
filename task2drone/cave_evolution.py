"""Evolve continuous frame geometry and categorical sensing in a native cave."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean

import numpy as np

from .bench import bench_catalog
from .catalog import Frame, build_vehicle
from .cave import cave_catalog, cave_mission
from .cave_live import BACKEND, FIDELITY, LiveBehavior, fly
from .cave_live_study import CASES, RESERVED, TRAIN, LiveEvaluator, settings
from .evaluation import EvaluationService
from .models import CandidateDesign
from .runtime import runtime_provenance

MOUNTS = ("lidar_2d_thermal", "depth_thermal", "lidar_3d_thermal")
ARM_MIN, ARM_MAX = 0.105, 0.150
CAP_USD = 1600.0
POPULATION_SIZE = 4


@dataclass(frozen=True)
class Genome:
    arm_m: float
    bundle: str

    def __post_init__(self):
        if not ARM_MIN <= self.arm_m <= ARM_MAX or self.bundle not in MOUNTS:
            raise ValueError("arm length or ranging hardware is outside the experiment")


def build_candidate(genome, spec):
    return fit_sensors(genome.arm_m, genome.bundle, spec)


def fit_sensors(arm_m, bundle, spec):
    """Interpolate the bare frame between the catalog anchors, then fit sensors."""
    if not ARM_MIN <= arm_m <= ARM_MAX:
        raise ValueError("arm outside the fitted frame range")
    catalog = cave_catalog()
    anchor = bench_catalog().frames["estimated_5in"]
    anchors = sorted(
        bench_catalog().frames.values(), key=lambda frame: frame.arm_length_m
    )
    arm = [frame.arm_length_m for frame in anchors]
    frame_id = f"estimated_5in~{bundle}~lightweight"
    assembly = catalog.frames[frame_id]
    mass = (
        assembly.mass_kg
        - anchor.mass_kg
        + np.interp(arm_m, arm, [f.mass_kg for f in anchors])
    )
    cost = (
        assembly.cost_usd
        - anchor.cost_usd
        + np.interp(arm_m, arm, [f.cost_usd for f in anchors])
    )
    assembly = Frame(float(mass), float(cost), arm_m)
    catalog = replace(
        catalog,
        frames={frame_id: assembly},
        catalog_id=f"{catalog.catalog_id}:continuous-frame:{arm_m.hex()}",
    )
    candidate = CandidateDesign("emax_2207_1900_dal5046", "tattu_1050_6s", frame_id)
    return catalog, build_vehicle(
        candidate, cave_mission(spec, budget_usd=CAP_USD), catalog
    )


def initial_population(rng):
    """Cover all ranging types before the first selection step."""
    bundles = (*MOUNTS, str(rng.choice(MOUNTS)))
    return [Genome(float(rng.uniform(ARM_MIN, ARM_MAX)), bundle) for bundle in bundles]


def next_population(rng, elite, runner_up):
    """Keep the winner, then mutate arm geometry and inherit or mutate sensing."""
    population = [elite]
    for parent in (elite, runner_up, elite):
        delta = float(rng.normal(0, 0.008))
        width = ARM_MAX - ARM_MIN
        remainder = (parent.arm_m + delta - ARM_MIN) % (2 * width)
        arm_m = ARM_MIN + min(remainder, 2 * width - remainder)
        bundle = parent.bundle
        if rng.random() < 0.30:
            bundle = str(
                rng.choice([mount for mount in MOUNTS if mount != parent.bundle])
            )
        population.append(Genome(float(arm_m), bundle))
    return population


def evaluate(genome):
    spec = CASES["shaft_dark"]
    catalog, vehicle = build_candidate(genome, spec)
    mission = cave_mission(spec, budget_usd=CAP_USD)
    service = EvaluationService(
        catalog,
        mission,
        LiveEvaluator(),
        max_evaluations=1,
        backend=BACKEND,
        fidelity=FIDELITY,
        inner_loop_settings=settings(spec),
    )
    trial = service.evaluate(vehicle.components)
    if not trial.results or "behavior_trials" not in trial.results[0].diagnostics:
        raise RuntimeError(f"candidate was rejected before flight: {genome}")
    result = trial.results[0]
    if result.status != "ok":
        raise RuntimeError(f"unresolved native flight: {genome} {result.failure_code}")
    diagnostics = result.diagnostics
    behavior = json.loads(diagnostics["selected_behavior"])
    trials = json.loads(diagnostics["behavior_trials"])
    best = next(row for row in trials if row["behavior"] == behavior)
    expected = best["runs"][0]
    outcome = fly(
        vehicle,
        replace(spec, seed=expected["layout_seed"]),
        LiveBehavior(**behavior),
        expected["observation_seed"],
        record=True,
    )
    for key in (
        "success",
        "failure_code",
        "time_s",
        "energy_wh",
        "depth_m",
        "plans",
        "contact",
    ):
        if outcome[key] != expected[key]:
            raise RuntimeError(f"candidate replay changed {key}: {genome}")
    return {
        "genome": asdict(genome),
        "vehicle": vehicle.to_dict(),
        "behavior": behavior,
        "rollouts": int(diagnostics["native_runs"]),
        "behavior_trials": trials,
        "training_successes": best["success_count"],
        "mean_time_s": best["time_s"],
        "mean_energy_wh": best["energy_wh"],
        "mean_depth_m": mean(row["depth_m"] for row in best["runs"]),
        "replay": {
            key: outcome[key]
            for key in (
                "success",
                "failure_code",
                "time_s",
                "depth_m",
                "events",
                "trajectory",
            )
        },
    }


def ranking(record):
    # Prefer completed layouts, then speed. If none completed, reward exploration.
    successes = record["training_successes"]
    return (
        -successes,
        record["mean_time_s"] if successes else -record["mean_depth_m"],
        record["mean_energy_wh"],
    )


def validate_winner(record, seed_pair):
    layout, noise = seed_pair
    spec = replace(CASES["shaft_dark"], seed=layout)
    _, vehicle = build_candidate(Genome(**record["genome"]), spec)
    outcome = fly(vehicle, spec, LiveBehavior(**record["behavior"]), noise)
    return {"layout_seed": layout, "observation_seed": noise, **outcome}


def run(output, seed, workers, generation_count):
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    population = initial_population(rng)
    generations = []
    records = []
    known = {}
    parent_ids = [None] * POPULATION_SIZE
    runtime = runtime_provenance()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for generation in range(generation_count):
            novel = list(dict.fromkeys(g for g in population if g not in known))
            for genome, record in zip(novel, pool.map(evaluate, novel)):
                record["id"] = len(records) + 1
                known[genome] = record
                records.append(record)
            candidates = [known[g] for g in population]
            ranked = sorted(candidates, key=ranking)
            elite, runner_up = ranked[:2]
            generations.append(
                {
                    "index": generation + 1,
                    "candidate_ids": [r["id"] for r in candidates],
                    "parent_ids": parent_ids,
                    "elite_id": elite["id"],
                    "runner_up_id": runner_up["id"],
                }
            )
            print(
                f"Generation {generation + 1}: "
                + ", ".join(
                    f"#{row['id']:02d} {row['genome']['arm_m'] * 1000:.1f} mm "
                    f"{row['genome']['bundle']} {row['training_successes']}/2 {row['mean_time_s']:.2f}s"
                    for row in candidates
                ),
                flush=True,
            )
            population = next_population(
                rng, Genome(**elite["genome"]), Genome(**runner_up["genome"])
            )
            parent_ids = [elite["id"], elite["id"], runner_up["id"], elite["id"]]
        reserved = list(pool.map(validate_winner, [elite] * len(RESERVED), RESERVED))
    summary = {
        "format": "task2drone-cave-arm-evolution-v1",
        "optimizer_seed": seed,
        "source_runtime": runtime,
        "fidelity": FIDELITY,
        "budget_usd": CAP_USD,
        "spec": asdict(CASES["shaft_dark"]),
        "training_seeds": TRAIN,
        "reserved": reserved,
        "arm_bounds_m": [ARM_MIN, ARM_MAX],
        "generations": generations,
        "winner_id": elite["id"],
        "training_rollouts": sum(r["rollouts"] for r in records),
        "recorded_replays": len(records),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with gzip.open(output / "candidates.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(records, stream, separators=(",", ":"), allow_nan=False)
    print(
        f"Frozen winner: {sum(r['success'] for r in reserved)}/{len(reserved)} reserved runs",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--generations", type=int, default=5)
    args = parser.parse_args()
    if args.seed < 0 or args.workers < 1 or args.generations < 2:
        parser.error(
            "Use a nonnegative seed, at least one worker, and at least two generations."
        )
    run(args.output, args.seed, args.workers, args.generations)


if __name__ == "__main__":
    main()
