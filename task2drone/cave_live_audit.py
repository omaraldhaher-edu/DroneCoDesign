"""Verify a completed native co-design archive without additional flights."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

from .cave_live_study import BEHAVIORS, TRAIN, RESERVED
from .cave_study import study_catalog
from .evaluation import Trial
from .search import DesignSpace


def audit(folder):
    root = Path(folder)
    summary = json.loads((root/"summary.json").read_text())
    protocol = json.loads((root/"protocol.json").read_text())
    if not summary["complete"] or summary["protocol"] != protocol:
        raise ValueError("incomplete or inconsistent experiment")
    repo = Path(__file__).resolve().parents[1]
    for name, sha in protocol["source_sha256"].items():
        snapshot = root/"source_snapshot"/name
        path = snapshot if snapshot.is_file() else repo/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"generating source changed: {name}")
    is_full = protocol["catalog_size"] == DesignSpace(study_catalog(True)).size
    space = DesignSpace(study_catalog(is_full))
    cases = {r["case"]:r for r in summary["cases"]}
    seen = {k:{} for k in cases}
    counters = Counter()
    with gzip.open(root/"trials.jsonl.gz","rt") as f:
        for line in f:
            case, idx, row = json.loads(line)
            trial = Trial.from_dict(row)
            if idx in seen[case] or space.index(trial.candidate)!=idx:
                raise ValueError(f"candidate identity/coverage mismatch: {case}/{idx}")
            seen[case][idx] = trial
            if trial.stage != "evaluate":
                continue
            diagnostics = trial.results[0].diagnostics
            if "behavior_trials" not in diagnostics:
                if diagnostics.get("native_runs") != "0":
                    raise ValueError("missing evaluation data")
                continue
            groups = json.loads(diagnostics["behavior_trials"])
            if len(groups)!=len(BEHAVIORS):
                raise ValueError("unequal behavior budget")
            for behavior in groups:
                flights = behavior["runs"]
                if [(r["layout_seed"],r["observation_seed"]) for r in flights]!=list(TRAIN):
                    raise ValueError("training scene/noise mismatch")
                success = [r for r in flights if r["success"]]
                if (behavior["success_count"]!=len(success)
                        or any(f["contact"] is not None or f["failure_code"] is not None or
                               not f["target_confirmed"] for f in success)):
                    raise ValueError("invalid success or behavior selection")
                if behavior["time_s"] != mean(r["time_s"] for r in (success or flights)):
                    raise ValueError("time aggregation mismatch")
                counters[case] += len(flights)
    for case, data in cases.items():
        if set(seen[case])!=set(range(space.size)) or data["native_training_runs"]!=counters[case]:
            raise ValueError(f"missing candidates or flights in {case}")
        for row in data["budgets"]:
            feasible = [(i,t) for i,t in seen[case].items() if t.feasible and t.vehicle.cost_usd<=row["budget_usd"]]
            winner = row["winner"]
            if row["feasible_designs"]!=len(feasible) or bool(winner)!=bool(feasible):
                raise ValueError("budget feasible count mismatch")
            if winner:
                idx,t = min(feasible, key=lambda it:(it[1].results[0].metrics.time_s,
                           it[1].results[0].metrics.energy_wh,it[1].vehicle.cost_usd,it[0]))
                if winner["index"] != idx or winner["candidate"]!=t.candidate.to_dict():
                    raise ValueError("winner/tiebreak mismatch")
        for fs in data["reserved"].values():
            if [(r["layout_seed"],r["observation_seed"]) for r in fs]!=list(RESERVED):
                raise ValueError("reserved seed mismatch")
            if any(r["success"] and (r["contact"] is not None or r["failure_code"] is not None) for r in fs):
                raise ValueError("invalid reserved success")
        if sum(map(len,data["reserved"].values()))!=data["reserved_native_runs"]:
            raise ValueError("reserved native run count mismatch")
    return {"candidates":sum(map(len,seen.values())),"native_training_flights":sum(counters.values()),
            "native_reserved_flights":sum(r["reserved_native_runs"] for r in cases.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.study),indent=2))


if __name__ == "__main__":
    main()
