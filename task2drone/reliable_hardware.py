"""Compare nominal and completion-first hardware selection in one archived racing cell."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from random import Random

from .evaluation import Trial
from .runtime import runtime_provenance
from .validation import (
    SWEEP_TRIALS, Attempt, FrozenPlan, Scenario, _attempts_per_plan, _digest, _evaluate_plan,
    _freeze, _iid_draw, _iid_stats, _paired_stats, _training_metrics, _write_json,
    choose_retiming, retime_scenarios, retime_variants,
)

CASE = "0.3 kg / 0.50 m"
TEST_SEEDS = range(3001, 3041)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_cell(source):
    archive = source / "validation_v1" / "retiming_v1"
    pilot = read_json(source / "candidate_2_pace_training.json")
    training, _ = retime_scenarios()
    for split in (read_json(archive / "scenarios.json")["training"], pilot["training_scenarios"]):
        if training != [Scenario.from_dict(s) for s in split]:
            raise ValueError("Training scenarios differ from the archived inputs")
    saved_plans = [FrozenPlan.from_dict(p) for p in read_json(archive / "frozen_plans.json")
                   if p["case_id"] == CASE]
    saved_plans.append(FrozenPlan.from_dict(pilot["frozen_plan"]))
    with gzip.open(source / SWEEP_TRIALS, "rt") as stream:
        trials = [Trial.from_dict(r["trial"]) for r in map(json.loads, stream)
                  if (r["payload_mass_kg"], r["gap_width_m"]) == (.3, .5)]
    ranked = sorted((t for t in trials if t.feasible), key=lambda t: t.ranking("time_s"))
    plans = []
    for rank, trial in enumerate(ranked, 1):
        plan = _freeze(CASE, f"Nominal rank {rank}", trial.requests[0], trial.results[0], SWEEP_TRIALS)
        for saved in saved_plans:
            if saved.request == plan.request and saved.plan == plan.plan:
                plan = saved
                break
        plans.append(plan)
    if not all(p in plans for p in saved_plans):
        raise ValueError("Archived training hardware or plan differs from the nominal sweep")

    saved_ids = {v.variant_id for p in saved_plans for v in retime_variants(p)}
    with (archive / "training.jsonl").open(encoding="utf-8") as stream:
        runs = [Attempt.from_dict(r) for r in map(json.loads, stream) if r["plan_id"] in saved_ids]
    runs.extend(Attempt.from_dict(r) for group in pilot["training_attempts"].values() for r in group)
    _attempts_per_plan(saved_ids, training, runs)
    return len(trials), plans, training, runs


def fly(job):
    request, variant, scenarios = job
    return [_evaluate_plan(request, variant.plan, scenario, variant.variant_id) for scenario in scenarios]


def collect(path, jobs, saved, pool):
    runs = list(saved)
    with path.open("x", encoding="utf-8") as stream:
        def record(rows):
            for row in rows:
                stream.write(json.dumps(row.to_dict(), allow_nan=False) + "\n")
            stream.flush()

        record(saved)
        for index, batch in enumerate(pool.map(fly, jobs), 1):
            record(batch)
            runs.extend(batch)
            if index % 10 == 0 or index == len(jobs):
                print(f"{path.stem}: {index}/{len(jobs)} new pace evaluations", flush=True)
    return runs


def score_training(plans, training, runs):
    variants = [v for p in plans for v in retime_variants(p)]
    by_id = _attempts_per_plan([v.variant_id for v in variants], training, runs)
    rows = {k: list(group.values()) for k, group in by_id.items()}
    results, selected = [], {}
    for rank, plan in enumerate(plans, 1):
        options = retime_variants(plan)
        chosen, state = choose_retiming(options, rows)
        if state == "unknown":
            raise ValueError(f"Training outcome unknown for nominal rank {rank}")
        if chosen:
            selected[rank] = chosen
        results.append({
            "rank": rank, "hardware": plan.request.vehicle.components.to_dict(),
            "role": plan.role, "nominal_time_s": plan.nominal_lap_time_s, "selection": state,
            "pace_scores": [_training_metrics(rows[v.variant_id]) for v in options],
            "multiplier": chosen.multiplier if chosen else None,
            "successes": _training_metrics(rows[chosen.variant_id])["successes"] if chosen else 0,
        })
    return results, selected


def run(source, output, workers):
    total, plans, training, saved = load_cell(source)
    output.mkdir(parents=True, exist_ok=False)
    start = runtime_provenance()
    test = [_iid_draw(f"holdout-{seed}", Random(seed)) for seed in TEST_SEEDS]
    inputs = [SWEEP_TRIALS, Path("candidate_2_pace_training.json")]
    inputs.extend(Path("validation_v1/retiming_v1") / f for f in
                  ("training.jsonl", "scenarios.json", "frozen_plans.json"))
    _write_json(output / "protocol.json", {
        "case": CASE, "catalog_count": total, "feasible_count": len(plans), "start": start,
        "inputs": {p.as_posix(): _digest(source / p) for p in inputs},
        "training": [s.to_dict() for s in training], "holdout": [s.to_dict() for s in test],
        "holdout_seeds": list(TEST_SEEDS), "reused_flights": len(saved),
        "selection": "Maximum training completions at individually trained pace; retain all hardware ties.",
        "controls": "Retimed nominal winner and fixed baseline, plus nominal winner at original pace.",
    })
    _write_json(output / "plans.json", [p.to_dict() for p in plans])
    seen = {a.plan_id for a in saved}
    jobs = [(p.request, v, training) for p in plans for v in retime_variants(p) if v.variant_id not in seen]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = collect(output / "training.jsonl", jobs, saved, pool)
        ranking, selected = score_training(plans, training, runs)
        top = max(r["successes"] for r in ranking)
        leaders = [r["rank"] for r in ranking if r["successes"] == top and top > 0]
        fixed, = (r["rank"] for r in ranking if r["role"] == "Fixed hardware")
        finalists = sorted(set(leaders + [1, fixed]))
        entries = [(rank, selected[rank], "trained") for rank in finalists]
        original = retime_variants(plans[0])[0]
        if original.variant_id != selected[1].variant_id:
            entries.append((1, original, "original"))
        frozen = [{"rank": rank, "pace": label, "variant_id": v.variant_id,
                   "target_s": v.plan.reference_lap_time_s} for rank, v, label in entries]
        _write_json(output / "selection.json", {"ranking": ranking, "leaders": leaders, "holdout_plans": frozen})
        print(f"Frozen training leaders: {leaders}; fixed baseline: {fixed}", flush=True)
        # Small batches keep workers busy when the shortlist contains only a few plans.
        jobs = [(plans[rank-1].request, v, test[i:i+4]) for rank, v, _ in entries for i in range(0, len(test), 4)]
        held = collect(output / "holdout.jsonl", jobs, [], pool)

    ordered = _attempts_per_plan([e["variant_id"] for e in frozen], test, held)
    rows = {key: [group[s.scenario_id] for s in test] for key, group in ordered.items()}
    reference = rows[selected[1].variant_id]
    _write_json(output / "holdout_summary.json", [
        {**e, **_iid_stats(rows[e["variant_id"]]),
         "paired_vs_retimed_nominal_winner": _paired_stats(rows[e["variant_id"]], reference)}
        for e in frozen])
    files = sorted(p for p in output.iterdir() if p.is_file())
    _write_json(output / "manifest.json", {
        "end": runtime_provenance(), "training_flights": len(runs), "reused_training": len(saved),
        "new_training": len(runs) - len(saved), "holdout_flights": len(held),
        "files": {p.name: _digest(p) for p in files},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for this experiment")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.source, args.output, args.workers)
