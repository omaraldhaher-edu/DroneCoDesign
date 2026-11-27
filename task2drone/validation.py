"""Held-out, frozen-plan racing under bounded MuJoCo plant perturbations."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field, replace
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from statistics import mean, median
from typing import Literal

import numpy as np

from .adapters.mujoco import (
    FlightOutcome, NATIVE_FAILURES, create_sim, ensure_runtime, estimated_power_w, run_flight,
)
from .adapters.tuned import selected_plan
from .evaluation import Trial, validate_response
from .inner import FlightPlan
from .models import EvaluationRequest, JsonModel
from .provenance import identifier
from .replay import load_flight
from .runtime import runtime_provenance

FORMAT = "task2drone-frozen-racing-v1"
RETIME_FORMAT = "task2drone-racing-retiming-v1"
NOMINAL_TIMESTEP_S = .002
CASES = ((.3, .5), (.6, .7), (.8, .35))
SWEEP_TRIALS = Path("joint_tuning_v1/trials.jsonl.gz")
SWEEP_SUMMARY = Path("joint_tuning_v1/sweep.json")
REFINEMENT = Path("joint_refinement_v1/winners/case_0/best_flight.json")
IID_BOUNDS = {
    "mass_scale": (.95, 1.05),
    "thrust_scale": (.90, 1.05),
    "motor_lag_scale": (.80, 1.25),
    "drag_scale": (.70, 1.30),
    "wind_x_m_s": (-2., 2.),
    "wind_y_m_s": (-2., 2.),
}
RETIME_MULTIPLIERS = (1., 1.2, 1.5, 2.)
RETIME_TRAIN_SEEDS = range(1001, 1009)
RETIME_TEST_SEEDS = range(2001, 2021)


@dataclass(frozen=True)
class Scenario(JsonModel):
    scenario_id: str
    kind: Literal["nominal", "iid", "stress"]
    mass_scale: float = 1.
    thrust_scale: float = 1.
    motor_lag_scale: float = 1.
    drag_scale: float = 1.
    wind_xy_m_s: tuple[float, float] = (0., 0.)
    timestep_s: float = NOMINAL_TIMESTEP_S
    schema_version: str = "1.0"

    def __post_init__(self):
        super().__post_init__()
        if min(self.mass_scale, self.thrust_scale, self.motor_lag_scale) <= 0 or self.drag_scale < 0:
            raise ValueError("mass, thrust and lag must be positive and drag nonnegative")
        if not .0005 <= self.timestep_s <= NOMINAL_TIMESTEP_S:
            raise ValueError("timestep must be between 0.5 and 2 ms")
        if self.kind == "nominal" and (
            (self.mass_scale, self.thrust_scale, self.motor_lag_scale, self.drag_scale) != (1.,) * 4
            or self.wind_xy_m_s != (0., 0.) or self.timestep_s != NOMINAL_TIMESTEP_S
        ):
            raise ValueError("nominal scenario cannot perturb the plant")


@dataclass(frozen=True)
class FrozenPlan(JsonModel):
    case_id: str
    role: str
    request: EvaluationRequest
    plan: FlightPlan
    nominal_lap_time_s: float
    nominal_lap_energy_wh: float
    source: str
    schema_version: str = "1.0"

    @property
    def plan_id(self) -> str:
        return identifier(self)


@dataclass(frozen=True)
class Attempt(JsonModel):
    plan_id: str
    scenario_id: str
    outcome: FlightOutcome
    telemetry: dict[str, float] = field(default_factory=dict)
    schema_version: str = "1.0"

    @property
    def status(self) -> str:
        if self.outcome.failure_code in NATIVE_FAILURES | {"ROLLOUT_TIMEOUT"}:
            return "unknown"
        return "success" if self.outcome.success else "mission_failure"


@dataclass(frozen=True)
class RetimingVariant(JsonModel):
    source_plan_id: str
    multiplier: float
    plan: FlightPlan
    schema_version: str = "1.0"

    @property
    def variant_id(self) -> str:
        return identifier(self)


def _iid_draw(scenario_id, rng):
    mass, thrust, lag, drag, wind_x, wind_y = [rng.uniform(*limits) for limits in IID_BOUNDS.values()]
    return Scenario(scenario_id, "iid", mass, thrust, lag, drag, (wind_x, wind_y))


def make_scenarios(seed: int, count: int) -> list[Scenario]:
    """Each IID draw and deterministic case is reused across every frozen plan."""
    if type(seed) is not int or type(count) is not int or count < 1:
        raise ValueError("an integer seed and a positive IID draw count are required")
    rng = Random(seed)
    scenarios = [Scenario("nominal", "nominal")]
    scenarios.extend(_iid_draw(f"iid-{index + 1:03d}", rng) for index in range(count))
    return scenarios + [
        Scenario("dt-1-ms", "stress", timestep_s=.001),
        Scenario("dt-0.5-ms", "stress", timestep_s=.0005),
        Scenario("mass-plus-8pct", "stress", mass_scale=1.08),
        Scenario("thrust-minus-15pct", "stress", thrust_scale=.85),
        Scenario("lag-plus-50pct", "stress", motor_lag_scale=1.5),
        Scenario("drag-plus-50pct", "stress", drag_scale=1.5),
        Scenario("wind-plus-x", "stress", wind_xy_m_s=(4., 0.)),
        Scenario("wind-minus-y", "stress", wind_xy_m_s=(0., -4.)),
        Scenario("combined", "stress", mass_scale=1.08, thrust_scale=.85,
                 motor_lag_scale=1.5, drag_scale=1.5, wind_xy_m_s=(4., -4.)),
    ]


def _freeze(case_id, role, request, result, source):
    validate_response(request, result)
    if result.status != "ok" or not result.metrics.success or any(v > 0 for v in result.constraint_violations.values()):
        raise ValueError(f"{case_id}, {role} does not have a feasible nominal plan")
    return FrozenPlan(case_id, role, request, selected_plan(request, result), result.metrics.time_s,
                      result.metrics.energy_wh, str(source))


def load_plans(source: Path) -> list[FrozenPlan]:
    """Freeze nominal winners and independently tuned fixed-vehicle plans from the archived trials."""
    grouped = {case: [] for case in CASES}
    with gzip.open(source / SWEEP_TRIALS, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            case = (row["payload_mass_kg"], row["gap_width_m"])
            if case in grouped:
                grouped[case].append(Trial.from_dict(row["trial"]))
    fixed = json.loads((source / SWEEP_SUMMARY).read_text())["fixed_hardware"]
    output = []
    for (payload, gap), trials in grouped.items():
        case = f"{payload:.1f} kg / {gap:.2f} m"
        winner = min((trial for trial in trials if trial.feasible), key=lambda trial: trial.ranking("time_s"))
        baseline, = (trial for trial in trials if trial.candidate.to_dict() == fixed)
        if winner == baseline:
            output.append(_freeze(case, "Both (32 proposals)", winner.requests[0], winner.results[0], SWEEP_TRIALS))
        else:
            for role, trial in (("Co-design", winner), ("Fixed hardware", baseline)):
                output.append(_freeze(case, role, trial.requests[0], trial.results[0], SWEEP_TRIALS))
    refined = load_flight(source / REFINEMENT)
    heavy = output[-1]
    if refined.request.vehicle != heavy.request.vehicle or refined.request.mission != heavy.request.mission:
        raise ValueError("refinement is for a different hardware/mission")
    output.append(_freeze(heavy.case_id, "Same hardware (96 proposals)",
                          refined.request, refined.result, REFINEMENT))
    return output


def apply_scenario(sim, scenario: Scenario) -> None:
    """Adjust actual plant parameters without updating nominal controller assumptions.

    Thrust effectiveness applies to the motor's wrench, so actuator state still
    represents nominal-equivalent effort for the nominal bench power curve.
    """
    scenario.__post_init__()
    if scenario.kind == "nominal":
        return
    mujoco = ensure_runtime()
    model = sim.model
    body = model.body("quad").id
    if scenario.mass_scale != 1.:
        model.body_mass[body] *= scenario.mass_scale
        model.body_inertia[body] *= scenario.mass_scale
        # mj_setConst uses its data argument as workspace at qpos0. A separate
        # MjData keeps the live state and actuator history intact.
        mujoco.mj_setConst(model, mujoco.MjData(model))
    model.actuator_gear[:] *= scenario.thrust_scale
    model.actuator_dynprm[:, 0] *= scenario.motor_lag_scale
    model.opt.density *= scenario.drag_scale
    model.opt.viscosity *= scenario.drag_scale
    model.opt.wind[:] = (*scenario.wind_xy_m_s, 0.)
    model.opt.timestep = scenario.timestep_s
    if hasattr(sim.ctrl, "_dt"):
        sim.ctrl._dt = scenario.timestep_s
    mujoco.mj_forward(model, sim.data)


def evaluate_frozen(frozen: FrozenPlan, scenario: Scenario) -> Attempt:
    """Execute one scored ordered lap using exactly the supplied nominal plan."""
    return _evaluate_plan(frozen.request, frozen.plan, scenario, frozen.plan_id)


def _evaluate_plan(request, plan, scenario, plan_id):
    mujoco = ensure_runtime()
    pace = plan.reference_lap_time_s
    telemetry = {}
    try:
        sim = create_sim(request, pace, plan=plan)
        apply_scenario(sim, scenario)
    except mujoco.FatalError as exc:
        outcome = FlightOutcome(pace, False, None, None, 0., 0., "SIMULATOR_ERROR",
                                f"Native simulator initialization failure: {exc}", [])
    else:
        outcome = run_flight(request, pace, plan=plan, telemetry=telemetry, simulation=sim)
    return Attempt(plan_id, scenario.scenario_id, outcome, telemetry)


def physics_checks(frozen: FrozenPlan) -> dict:
    """Measure independent local plant checks with nominal controller parameters."""
    mujoco = ensure_runtime()
    request, plan = frozen.request, frozen.plan
    vehicle = request.vehicle
    sim = create_sim(request, plan.reference_lap_time_s, plan=plan)
    model, data = sim.model, sim.data
    body = model.body("quad").id
    data.qpos[2] = 2.
    gravity = float(-model.opt.gravity[2])
    hover_n = vehicle.total_mass_kg * gravity / len(data.act)
    data.act[:] = data.ctrl[:] = hover_n
    mujoco.mj_forward(model, data)
    checks = {
        "model_mass_kg": float(model.body_subtreemass[body]),
        "expected_mass_kg": vehicle.total_mass_kg,
        "model_principal_inertia_kg_m2": model.body_inertia[body].tolist(),
        "expected_principal_inertia_kg_m2": vehicle.inertia_diagonal_kg_m2,
        "hover_actuator_command_n": hover_n,
        "hover_vertical_accel_m_s2": float(data.qacc[2]),
        "power_at_zero_thrust_w": estimated_power_w(vehicle, np.zeros(4)),
        "estimated_power_at_hover_w": estimated_power_w(vehicle, data.act),
        "expected_power_at_zero_thrust_w": vehicle.avionics_power_w,
        "expected_derated_hover_vertical_accel_m_s2": -.1 * gravity,
    }
    apply_scenario(sim, Scenario("physics", "stress", thrust_scale=.9, motor_lag_scale=1.25,
                                 wind_xy_m_s=(2., 0.)))
    checks["derated_hover_vertical_accel_m_s2"] = float(data.qacc[2])
    checks["wind_passive_force_x_n"] = float(data.qfrc_passive[0])
    data.act[:] = 0.
    mujoco.mj_step(model, data)
    checks["lag_command_step_ratio"] = float(np.mean(data.act)) / (
        hover_n * model.opt.timestep / sim.design.motor_time_const)

    # Cross-check the scorer's energy integral on a one-step flight ending at
    # the reserve limit. Nominal effort remains the input to the bench curve.
    tiny_vehicle = replace(vehicle, battery_energy_wh=1e-12)
    tiny_request = replace(request, vehicle=tiny_vehicle)
    energy_sim = create_sim(request, plan.reference_lap_time_s, plan=plan)
    measured = run_flight(tiny_request, plan.reference_lap_time_s, plan=plan, simulation=energy_sim)
    expected_energy = estimated_power_w(vehicle, energy_sim.data.act) * energy_sim.model.opt.timestep / 3600.
    checks["energy_step_error_wh"] = measured.flight_energy_wh - expected_energy
    checks["energy_reserve_termination"] = measured.failure_code
    return checks


def _wilson_95(successes, trials):
    z = 1.959963984540054
    p = successes / trials
    scale = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / scale
    radius = z * math.sqrt((p * (1 - p) + z**2 / (4 * trials)) / trials) / scale
    return [max(0., center - radius), min(1., center + radius)]


def _attempts_per_plan(plan_ids, scenarios, attempts):
    scenario_ids = {s.scenario_id for s in scenarios}
    lookup = {(a.plan_id, a.scenario_id): a for a in attempts}
    if len(set(plan_ids)) != len(plan_ids) or len(scenario_ids) != len(scenarios) or len(lookup) != len(attempts):
        raise ValueError("duplicate plan, scenario or attempt identity")
    if lookup.keys() != {(p, s) for p in plan_ids for s in scenario_ids}:
        raise ValueError("missing or unexpected plan/scenario attempt")
    return {p: {s: lookup[p, s] for s in scenario_ids} for p in plan_ids}


def _successful_medians(rows):
    succeeded = [row.outcome for row in rows if row.status == "success"]
    return {metric: median(getattr(outcome, metric) for outcome in succeeded) if succeeded else None
            for metric in ("lap_time_s", "lap_energy_wh")}


def _iid_stats(rows):
    count = len(rows)
    statuses = Counter(row.status for row in rows)
    success, unknown = statuses["success"], statuses["unknown"]
    return {
        "trials": count,
        "successes": success,
        "mission_failures": statuses["mission_failure"],
        "unknown": unknown,
        "failure_codes": dict(Counter(row.outcome.failure_code for row in rows if row.outcome.failure_code)),
        "observed_success_fraction_bounds": [success / count, (success + unknown) / count],
        "wilson_95": _wilson_95(success, count) if unknown == 0 else None,
        "medians_given_success": _successful_medians(rows),
    }


def _paired_stats(left_rows, right_rows):
    cases = Counter()
    time_deltas, energy_deltas = [], []
    for l, r in zip(left_rows, right_rows, strict=True):
        if "unknown" in (l.status, r.status):
            cases["unknown"] += 1
        elif l.status == r.status == "success":
            cases["both_succeeded"] += 1
            time_deltas.append(l.outcome.lap_time_s - r.outcome.lap_time_s)
            energy_deltas.append(l.outcome.lap_energy_wh - r.outcome.lap_energy_wh)
        elif l.status == r.status:
            cases["neither_succeeded"] += 1
        else:
            cases["left_only" if l.status == "success" else "right_only"] += 1
    return {
        "iid_pair_counts": {key: cases[key] for key in (
            "both_succeeded", "left_only", "right_only", "neither_succeeded", "unknown")},
        "median_paired_time_delta_s_left_minus_right": median(time_deltas) if time_deltas else None,
        "median_paired_energy_delta_wh_left_minus_right": median(energy_deltas) if energy_deltas else None,
    }


def _comparison(left, right, ids, by_plan):
    left_rows, right_rows = by_plan[left.plan_id], by_plan[right.plan_id]
    return {
        "case_id": left.case_id,
        "left_role": left.role,
        "right_role": right.role,
        "nominal_time_delta_s_left_minus_right": left.nominal_lap_time_s - right.nominal_lap_time_s,
        **_paired_stats([left_rows[s] for s in ids], [right_rows[s] for s in ids]),
    }


def summarize(plans: list[FrozenPlan], scenarios: list[Scenario], attempts: list[Attempt]) -> dict:
    by_plan = _attempts_per_plan([plan.plan_id for plan in plans], scenarios, attempts)
    iid_ids = [s.scenario_id for s in scenarios if s.kind == "iid"]
    stress_ids = [s.scenario_id for s in scenarios if s.kind == "stress"]
    nominals = [s.scenario_id for s in scenarios if s.kind == "nominal"]
    if len(nominals) != 1 or not iid_ids:
        raise ValueError("report needs exactly one nominal scenario and at least one IID draw")
    output, groups = [], {}
    for plan in plans:
        groups.setdefault(plan.case_id, []).append(plan)
        rows = by_plan[plan.plan_id]
        nominal = rows[nominals[0]]
        iid = [rows[s] for s in iid_ids]
        succeeded_nominal = (
            nominal.status == "success"
            and math.isclose(nominal.outcome.lap_time_s, plan.nominal_lap_time_s, abs_tol=1e-8, rel_tol=0)
            and math.isclose(nominal.outcome.lap_energy_wh, plan.nominal_lap_energy_wh, abs_tol=1e-10, rel_tol=0)
        )
        output.append({
            "case_id": plan.case_id,
            "role": plan.role,
            "plan_id": plan.plan_id,
            "hardware": plan.request.vehicle.components.to_dict(),
            "nominal_lap_time_s": nominal.outcome.lap_time_s,
            "nominal_lap_energy_wh": nominal.outcome.lap_energy_wh,
            "nominal_reproduced": succeeded_nominal,
            "iid": _iid_stats(iid),
            "stress": {s: rows[s].status for s in stress_ids},
            "stress_failure_codes": {s: rows[s].outcome.failure_code for s in stress_ids if rows[s].outcome.failure_code},
            "timestep_checks": {s: {"status": rows[s].status,
                                    "lap_time_s": rows[s].outcome.lap_time_s,
                                    "lap_energy_wh": rows[s].outcome.lap_energy_wh}
                                for s in stress_ids if s.startswith("dt-")},
        })
    return {
        "format": FORMAT,
        "flights": len(attempts),
        "nominal_reproduced": sum(row["nominal_reproduced"] for row in output),
        "plans": output,
        "paired": [_comparison(pair[0], pair[1], iid_ids, by_plan)
                   for pair in groups.values() if len(pair) == 2],
    }


def _plot_summary(summary, attempts, scenarios, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    iid_ids = {scenario.scenario_id for scenario in scenarios if scenario.kind == "iid"}
    colors = ("#156a8d", "#b25418")
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.5), sharey=True,
                             gridspec_kw={"width_ratios": [1.15, 1, 1]})
    positions = (5.5, 4.5, 3.0, 2.0, .5, -.5)
    plans = summary["plans"]
    for i, (y, row) in enumerate(zip(positions, plans, strict=True)):
        color = colors[i % 2]
        iid = row["iid"]
        bounds = iid["observed_success_fraction_bounds"]
        interval = iid["wilson_95"] or bounds
        axes[0].hlines(y, *interval, color=color, linewidth=2.0, alpha=.7)
        axes[0].scatter(bounds[0], y, color=color, s=42, zorder=3)
        axes[0].annotate(f"{iid['successes']}/{iid['trials']}", (bounds[0], y), xytext=(0, 10),
                         textcoords="offset points", ha="center", fontsize=9)
        successes = [a.outcome for a in attempts if a.plan_id == row["plan_id"]
                     and a.scenario_id in iid_ids and a.status == "success"]
        for ax, metric in zip(axes[1:], ("lap_time_s", "lap_energy_wh"), strict=True):
            ax.scatter([getattr(a, metric) for a in successes], [y] * len(successes),
                       color=color, s=19, alpha=.38, linewidths=0)
            if row[f"nominal_{metric}"] is not None:
                ax.scatter(row[f"nominal_{metric}"], y, facecolor="white", edgecolor=color,
                           s=38, marker="D", linewidths=1.5, zorder=4)

    axes[0].set_yticks(positions, [f"{row['case_id']}\n{row['role']}" for row in plans], fontsize=9)
    axes[0].set_xlim(-.08, 1.08)
    axes[0].set_ylim(-1.25, 6.35)
    axes[0].xaxis.set_major_formatter(PercentFormatter(1.))
    for ax, title in zip(axes, ("Held-out completion", "Measured lap time (s)", "Estimated lap energy (Wh)"), strict=True):
        ax.set_title(title, loc="left", fontsize=10, pad=9)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#d9e1e5")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b9c3c9")
        for separator in (3.75, 1.25):
            ax.axhline(separator, color="#e0e7ea", linewidth=.7)
    legend = [
        Line2D([], [], color="#314a5a", marker="o", label="Completion with 95% Wilson interval"),
        Line2D([], [], color="#314a5a", marker="o", alpha=.45, linestyle="None", label="Completed held-out lap"),
        Line2D([], [], color="#314a5a", marker="D", markerfacecolor="white", linestyle="None", label="Nominal lap"),
    ]
    fig.suptitle("Frozen racing plans under held-out plant perturbations", x=.205, y=.98, ha="left",
                 fontsize=15, fontweight="bold")
    fig.legend(handles=legend, ncol=3, loc="lower center", bbox_to_anchor=(.59, .01), frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=.205, right=.98, top=.83, bottom=.17, wspace=.18)
    for ext in ("png", "svg"):
        fig.savefig(output / f"robustness.{ext}", dpi=200)
    plt.close(fig)


def _write_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _digest(path):
    return {"bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()}


def run_study(source: Path, output: Path, *, seed: int = 20261127, count: int = 20) -> dict:
    start = runtime_provenance()
    plans, scenarios = load_plans(source), make_scenarios(seed, count)
    attempts = [evaluate_frozen(plan, scenario) for plan in plans for scenario in scenarios]
    summary = summarize(plans, scenarios, attempts)
    checks = {plan.plan_id: physics_checks(plan) for plan in plans}
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "frozen_plans.json", [plan.to_dict() for plan in plans])
    _write_json(output / "scenarios.json", [scenario.to_dict() for scenario in scenarios])
    _write_json(output / "summary.json", summary)
    _write_json(output / "physics_checks.json", checks)
    with (output / "flights.jsonl").open("w") as handle:
        for attempt in attempts:
            handle.write(json.dumps(attempt.to_dict(), sort_keys=True, allow_nan=False) + "\n")
    _plot_summary(summary, attempts, scenarios, output)
    end = runtime_provenance()
    _write_json(output / "manifest.json", {
        "format": FORMAT,
        "iid_seed": seed,
        "iid_count": count,
        "iid_parameters_uniform_independent": IID_BOUNDS,
        "source_files": {str(path): _digest(source / path) for path in (SWEEP_TRIALS, SWEEP_SUMMARY, REFINEMENT)},
        "experiment_start": start,
        "experiment_end": end,
        "files": {name: _digest(output / name) for name in (
            "frozen_plans.json", "scenarios.json", "summary.json", "physics_checks.json",
            "flights.jsonl", "robustness.png", "robustness.svg")},
    })
    return summary


def verify_study(output: Path) -> dict:
    manifest = json.loads((output / "manifest.json").read_text())
    files = manifest["files"]
    expected = {"frozen_plans.json", "scenarios.json", "summary.json", "physics_checks.json", "flights.jsonl",
                "robustness.png", "robustness.svg"}
    if manifest["format"] != FORMAT or set(files) != expected:
        raise ValueError("unsupported validation format or incomplete file inventory")
    for name, digest in files.items():
        if _digest(output / name) != digest:
            raise ValueError(f"validation file integrity mismatch: {name}")
    plans = [FrozenPlan.from_dict(row) for row in json.loads((output / "frozen_plans.json").read_text())]
    scenarios = [Scenario.from_dict(row) for row in json.loads((output / "scenarios.json").read_text())]
    if scenarios != make_scenarios(manifest["iid_seed"], manifest["iid_count"]):
        raise ValueError("scenarios do not reproduce from the manifest seed")
    attempts = [Attempt.from_json(line) for line in (output / "flights.jsonl").read_text().splitlines()]
    report = summarize(plans, scenarios, attempts)
    if report != json.loads((output / "summary.json").read_text()):
        raise ValueError("validation summary does not match raw runs")
    if report["nominal_reproduced"] != len(plans):
        raise ValueError("one or more nominal plans did not reproduce archived time and energy")
    return report


def retime_scenarios() -> tuple[list[Scenario], list[Scenario]]:
    training = [_iid_draw(f"train-{seed}", Random(seed)) for seed in RETIME_TRAIN_SEEDS]
    test = [Scenario("nominal", "nominal")] + [
        _iid_draw(f"test-{seed}", Random(seed)) for seed in RETIME_TEST_SEEDS]
    return training, test


def retime_variants(frozen: FrozenPlan) -> list[RetimingVariant]:
    return [RetimingVariant(frozen.plan_id, multiplier,
                            replace(frozen.plan, reference_lap_time_s=min(
                                25., frozen.plan.reference_lap_time_s * multiplier)))
            for multiplier in RETIME_MULTIPLIERS]


def _training_metrics(rows):
    successes = [row.outcome for row in rows if row.status == "success"]
    return {"successes": len(successes), "unknown": sum(row.status == "unknown" for row in rows),
            "mean_time_all_complete_s": mean(outcome.lap_time_s for outcome in successes)
            if len(successes) == len(rows) else None}


def choose_retiming(variants, results):
    scores = {v.variant_id: _training_metrics(results[v.variant_id]) for v in variants}
    if any(score["unknown"] for score in scores.values()):
        return None, "unknown"
    if not any(score["successes"] for score in scores.values()):
        return None, "no_training_success"

    def rank(variant):
        score = scores[variant.variant_id]
        return -score["successes"], score["mean_time_all_complete_s"] or 0., variant.multiplier

    return min(variants, key=rank), "selected"


def _retiming_selections(plans, variants, scenarios, attempts):
    by_variant = _attempts_per_plan([v.variant_id for v in variants], scenarios, attempts)
    return [choose_retiming([v for v in variants if v.source_plan_id == plan.plan_id],
                            {key: list(rows.values()) for key, rows in by_variant.items()})
            for plan in plans]


def _test_variants(plans, variants, selections):
    per_plan = []
    for plan, (chosen, _) in zip(plans, selections, strict=True):
        original, = (v for v in variants if v.source_plan_id == plan.plan_id and v.multiplier == 1.)
        per_plan.append([original, chosen] if chosen is not None and chosen != original else [original])
    return per_plan


def _retiming_summary(plans, variants, training, test, train_attempts, test_attempts):
    selections = _retiming_selections(plans, variants, training, train_attempts)
    test_sets = _test_variants(plans, variants, selections)
    train_rows = _attempts_per_plan([v.variant_id for v in variants], training, train_attempts)
    test_rows = _attempts_per_plan([v.variant_id for group in test_sets for v in group], test, test_attempts)
    iid_ids = [scenario.scenario_id for scenario in test if scenario.kind == "iid"]

    def test_stats(variant):
        rows = test_rows[variant.variant_id]
        nominal = rows["nominal"]
        return {"status_nominal": nominal.status, "nominal_lap_time_s": nominal.outcome.lap_time_s,
                "nominal_lap_energy_wh": nominal.outcome.lap_energy_wh,
                "iid": _iid_stats([rows[s] for s in iid_ids])}

    designs = []
    for plan, (chosen, state), tested in zip(plans, selections, test_sets, strict=True):
        original = tested[0]
        control = test_stats(original)
        if (control["status_nominal"] != "success"
            or not math.isclose(control["nominal_lap_time_s"], plan.nominal_lap_time_s, rel_tol=0, abs_tol=1e-8)
            or not math.isclose(control["nominal_lap_energy_wh"], plan.nominal_lap_energy_wh, rel_tol=0, abs_tol=1e-10)):
            raise ValueError("unretimed nominal control did not reproduce its input archive")

        pairs = None
        if chosen is not None:
            pairs = _paired_stats([test_rows[chosen.variant_id][s] for s in iid_ids],
                                  [test_rows[original.variant_id][s] for s in iid_ids])
        designs.append({
            "case_id": plan.case_id, "role": plan.role, "source_plan_id": plan.plan_id,
            "training_status": state, "chosen_multiplier": chosen.multiplier if chosen else None,
            "chosen_variant_id": chosen.variant_id if chosen else None,
            "training": [{"multiplier": v.multiplier, **_training_metrics(list(train_rows[v.variant_id].values()))}
                         for v in variants if v.source_plan_id == plan.plan_id],
            "test_unretimed": control,
            "test_retimed": test_stats(chosen) if chosen else None,
            "test_pair_comparison_retimed_minus_unretimed": pairs,
        })
    return {"format": RETIME_FORMAT, "training_flights": len(train_attempts),
            "test_flights": len(test_attempts), "designs": designs}


def _write_attempts(path, attempts):
    with path.open("w") as handle:
        for attempt in attempts:
            handle.write(json.dumps(attempt.to_dict(), sort_keys=True, allow_nan=False) + "\n")


def _retiming_plot(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    colors = ("#526571", "#247b71")
    for y, row in enumerate(reversed(report["designs"])):
        for offset, key, color in zip((.09, -.09), ("test_unretimed", "test_retimed"), colors, strict=True):
            if row[key] is None:
                continue
            iid = row[key]["iid"]
            bounds = iid["observed_success_fraction_bounds"]
            axes[0].hlines(y + offset, *(iid["wilson_95"] or bounds), color=color, alpha=.65)
            axes[0].scatter(bounds[0], y + offset, s=33, color=color)
            lap_time = iid["medians_given_success"]["lap_time_s"]
            if lap_time is not None:
                axes[1].scatter(lap_time, y + offset, s=33, color=color)
    rows = list(reversed(report["designs"]))
    axes[0].set_yticks(range(len(rows)), [f"{row['case_id']} · {row['role']}" for row in rows], fontsize=9)
    axes[0].set_xlim(-.05, 1.05)
    axes[0].xaxis.set_major_formatter(PercentFormatter(1.))
    for ax, label in zip(axes, ("Held-out completion (95% Wilson interval)", "Median completed lap time (s)"), strict=True):
        ax.set_xlabel(label, fontsize=10)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-.5, len(rows) - .5)
        ax.grid(axis="x", color="#d9e1e5")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b9c3c9")
    fig.suptitle("Retiming the same hardware and controller gains", x=.27, y=.96, ha="left",
                 fontsize=14, fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=color, marker="o", label=label, linestyle="None")
                        for color, label in zip(colors, ("Original pace", "Trained pace"), strict=True)],
               ncol=2, loc="lower center", bbox_to_anchor=(.61, .012), frameon=False, fontsize=9)
    fig.subplots_adjust(left=.27, right=.99, top=.84, bottom=.26, wspace=.14)
    for ext in ("png", "svg"):
        fig.savefig(output / f"retiming.{ext}", dpi=200)
    plt.close(fig)


def run_retiming(source: Path, output: Path) -> dict:
    start = runtime_provenance()
    # The narrow-gap pair is a tuning-depth comparison on one vehicle. Reserve
    # this experiment for two equal-budget co-design/fixed-hardware pairs.
    plans = [p for p in load_plans(source) if p.role in ("Co-design", "Fixed hardware")]
    variants = [variant for plan in plans for variant in retime_variants(plan)]
    training, test = retime_scenarios()
    requests = {plan.plan_id: plan.request for plan in plans}

    def execute(groups, scenarios):
        return [_evaluate_plan(requests[v.source_plan_id], v.plan, scenario, v.variant_id)
                for v in groups for scenario in scenarios]

    train_attempts = execute(variants, training)
    selections = _retiming_selections(plans, variants, training, train_attempts)
    test_sets = _test_variants(plans, variants, selections)
    test_attempts = execute([v for group in test_sets for v in group], test)
    summary = _retiming_summary(plans, variants, training, test, train_attempts, test_attempts)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "frozen_plans.json", [plan.to_dict() for plan in plans])
    _write_json(output / "variants.json", [variant.to_dict() for variant in variants])
    _write_json(output / "scenarios.json", {"training": [s.to_dict() for s in training],
                                           "test": [s.to_dict() for s in test]})
    _write_json(output / "summary.json", summary)
    _write_attempts(output / "training.jsonl", train_attempts)
    _write_attempts(output / "test.jsonl", test_attempts)
    _retiming_plot(summary, output)
    end = runtime_provenance()
    _write_json(output / "manifest.json", {
        "format": RETIME_FORMAT, "training_seeds": list(RETIME_TRAIN_SEEDS), "test_seeds": list(RETIME_TEST_SEEDS),
        "pace_multipliers": RETIME_MULTIPLIERS, "iid_parameters_uniform_independent": IID_BOUNDS,
        "source_files": {str(path): _digest(source / path) for path in (SWEEP_TRIALS, SWEEP_SUMMARY)},
        "experiment_start": start, "experiment_end": end,
        "files": {name: _digest(output / name) for name in (
            "frozen_plans.json", "variants.json", "scenarios.json", "summary.json", "training.jsonl", "test.jsonl",
            "retiming.png", "retiming.svg")},
    })
    return summary


def verify_retiming(output: Path) -> dict:
    manifest = json.loads((output / "manifest.json").read_text())
    expected = {"frozen_plans.json", "variants.json", "scenarios.json", "summary.json", "training.jsonl", "test.jsonl",
                "retiming.png", "retiming.svg"}
    if manifest["format"] != RETIME_FORMAT or manifest["files"].keys() != expected:
        raise ValueError("unsupported retiming format or incomplete file inventory")
    for name, digest in manifest["files"].items():
        if _digest(output / name) != digest:
            raise ValueError(f"retiming file integrity mismatch: {name}")
    plans = [FrozenPlan.from_dict(row) for row in json.loads((output / "frozen_plans.json").read_text())]
    variants = [RetimingVariant.from_dict(row) for row in json.loads((output / "variants.json").read_text())]
    if variants != [variant for plan in plans for variant in retime_variants(plan)]:
        raise ValueError("archived retiming variants differ from declared multipliers")
    splits = json.loads((output / "scenarios.json").read_text())
    training, test = ([Scenario.from_dict(row) for row in splits[split]] for split in ("training", "test"))
    if (training, test) != retime_scenarios():
        raise ValueError("archived retiming scenarios differ from declared seeds")
    attempts = [[Attempt.from_json(line) for line in (output / f"{split}.jsonl").read_text().splitlines()]
                for split in ("training", "test")]
    report = _retiming_summary(plans, variants, training, test, *attempts)
    if report != json.loads((output / "summary.json").read_text()):
        raise ValueError("retiming summary does not match raw runs")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--count", type=int, default=20, help="number of common IID draws per plan")
    parser.add_argument("--verify", action="store_true", help="verify hashes, scenario draws, and metrics")
    parser.add_argument("--retime", action="store_true", help="run or verify the separate robust retiming study")
    args = parser.parse_args()
    try:
        if args.retime:
            output = args.output or Path("results/validation_v1/retiming_v1")
            if not args.verify:
                run_retiming(args.source, output)
            report = verify_retiming(output)
            print(json.dumps({key: report[key] for key in ("training_flights", "test_flights")}, indent=2))
        else:
            output = args.output or Path("results/validation_v1")
            if not args.verify:
                run_study(args.source, output, seed=args.seed, count=args.count)
            report = verify_study(output)
            print(json.dumps({"flights": report["flights"], "plans": len(report["plans"]),
                              "nominal_reproduced": report["nominal_reproduced"]}, indent=2))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
