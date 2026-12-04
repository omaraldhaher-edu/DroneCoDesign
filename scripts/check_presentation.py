"""Recompute the displayed results from the archived flights using only Python 3."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RL = ROOT / "docs/rl_inner_loop"
CODESIGN = RL / "codesign"


def check(label, measured, expected):
    if measured != expected:
        raise ValueError(f"{label}: expected {expected}, measured {measured}")
    print(f"  {label}: {measured}")


def reduction(initial, final):
    return 100 * (1 - final / initial)


def catalog_racing(budget_dir):
    print("Slides 4–5 | Catalog hardware with a tuned controller")
    cells = json.loads((RESULTS / "joint_tuning_v1/sweep.json").read_text())["cells"]
    feasible = [c for c in cells if c["status"] == "feasible"]
    check("feasible cells / all cells", (len(feasible), len(cells)), (16, 25))
    gains = [
        reduction(c["fixed_hardware"]["time_s"], c["best"]["time_s"]) for c in feasible
    ]
    check("median lap reduction (%)", round(median(gains), 2), 4.82)
    peak = feasible[gains.index(max(gains))]
    check(
        "largest gain (kg, gap m, baseline s, winner s, %)",
        (
            peak["payload_mass_kg"],
            peak["gap_width_m"],
            round(peak["fixed_hardware"]["time_s"], 2),
            round(peak["best"]["time_s"], 2),
            round(max(gains), 1),
        ),
        (0.3, 0.5, 5.75, 4.07, 29.3),
    )
    with (budget_dir / "flights.jsonl").open() as stream:
        flights = [json.loads(line) for line in stream]
    check("budget flight records", len(flights), 1024)
    courses = {r["course"] for r in flights}
    check("number of courses", len(courses), 4)
    for course in sorted(courses):
        finishes = [r for r in flights if r["course"] == course and r["success"]]
        winners = [
            min(
                (r for r in finishes if r["cost_usd"] <= cap),
                key=lambda r: r["lap_time_s"],
            )
            for cap in (210, 240, 300)
        ]
        low, middle, high = winners
        check(
            f"{course}: same best lap at $240 and $300",
            middle["lap_time_s"],
            high["lap_time_s"],
        )
        if course == "Open":
            check(
                "open course (cost, lap) at $210 and $240",
                [(r["cost_usd"], round(r["lap_time_s"], 2)) for r in winners[:2]],
                [(208.95, 4.40), (221.95, 3.98)],
            )
            check(
                "lap reduction (%)",
                round(reduction(low["lap_time_s"], middle["lap_time_s"]), 1),
                9.5,
            )


def rl_racing():
    print("Slides 6–9 | Design-conditioned racing policy")
    demo = json.loads((RL / "results/run_data/ft_r7_s0/mujoco_best.json").read_text())
    nominal = next(
        r for r in demo["rows"] if r["scenario"] == "nominal" and r["rank"] == 7
    )
    check("fine-tuned RL demo lap (s)", round(nominal["lap_time_s"], 2), 2.75)
    policies = json.loads((CODESIGN / "generalization.json").read_text())["policies"]
    for name, expected in (("cond_dr_s1", 24), ("cont_big", 63)):
        rows = policies[name]["per_design"]
        check(
            f"{name}: reliable / unseen",
            (sum(r["success_rate"] >= 0.95 for r in rows), len(rows)),
            (expected, 64),
        )
    big = [r["lap_s"] for r in policies["cont_big"]["per_design"]]
    long = [r["lap_s"] for r in policies["cont_long"]["per_design"]]
    check(
        "larger network faster on paired designs",
        sum(b < a for a, b in zip(long, big)),
        64,
    )
    paired = [reduction(a, b) for a, b in zip(long, big)]
    check("paired lap reduction vs cont_long (%)", round(median(paired), 1), 8.4)
    finalists = json.loads((CODESIGN / "cont_big_laps10/finalists.json").read_text())
    expected = {
        "fixed baseline (catalog rank 7)": (2.47, 1.73),
        "CMA-ES optimum [speed]": (2.23, 2.15),
        "CMA-ES optimum [balanced]": (2.54, 1.16),
        "CMA-ES optimum [efficiency]": (2.82, 0.81),
    }
    by_label = {r["label"]: r["holdout"] for r in finalists}
    for name, pair in expected.items():
        r = by_label[name]
        check(
            f"{name} (s, Wh/lap)",
            (round(r["lap_s"], 2), round(r["lap_energy_wh"], 2)),
            pair,
        )
    base = by_label["fixed baseline (catalog rank 7)"]
    check(
        "speed lap reduction (%)",
        round(reduction(base["lap_s"], by_label["CMA-ES optimum [speed]"]["lap_s"]), 1),
        9.8,
    )
    check(
        "efficiency energy reduction (%)",
        round(
            reduction(
                base["lap_energy_wh"],
                by_label["CMA-ES optimum [efficiency]"]["lap_energy_wh"],
            )
        ),
        53,
    )


def caves(directory):
    print("Slides 10–11 | Marker confirmation and return")
    sensors = ["lidar_2d", "lidar_2d_thermal", "depth_thermal", "lidar_3d_thermal"]
    for case, times in [
        ("branch_dark", [None, 27.1, 30.2, 28.1]),
        ("shaft_dark", [None, None, 38.1, 36.0]),
    ]:
        for sensor, seconds in zip(sensors, times):
            with gzip.open(directory / f"{case}_{sensor}.json.gz", "rt") as stream:
                result = json.load(stream)["replay"]
            expected = (
                (False, "TARGET_NOT_CONFIRMED", 85.0)
                if seconds is None
                else (True, None, seconds)
            )
            check(
                f"{case} / {sensor}",
                (result["success"], result["failure_code"], round(result["time_s"], 1)),
                expected,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cave-dir", type=Path, default=RESULTS / "presentation_caves/flights"
    )
    parser.add_argument(
        "--budget-dir", type=Path, default=RESULTS / "bench_pace_grid_v1"
    )
    args = parser.parse_args()
    catalog_racing(args.budget_dir)
    rl_racing()
    caves(args.cave_dir)
