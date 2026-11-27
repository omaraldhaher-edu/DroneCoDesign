"""Re-score archived successful racing flights with integrated-pose contacts."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal

import numpy as np

from .adapters.mujoco import FlightOutcome, NATIVE_FAILURES, create_sim, ensure_runtime, run_flight
from .adapters.tuned import selected_plan
from .inner import FlightPlan
from .models import EvaluationRequest, JsonModel
from .provenance import identifier
from .replay import load_flight
from .runtime import runtime_provenance
from .validation import Attempt, FrozenPlan, RetimingVariant, Scenario, apply_scenario

FORMAT = "task2drone-race-collision-audit-v1"
SWEEP_WINNERS = Path("joint_tuning_v1/winners")
REFINEMENT_WINNERS = Path("joint_refinement_v1/winners")
VALIDATION = Path("validation_v1")
INIT_FAILURES = NATIVE_FAILURES | {"ROLLOUT_TIMEOUT"}


@dataclass(frozen=True)
class AuditConfiguration(JsonModel):
    request: EvaluationRequest
    plan: FlightPlan
    scenario: Scenario
    contact_policy: Literal["post-mj_step-scratch-mj_forward-v1"] = "post-mj_step-scratch-mj_forward-v1"
    schema_version: str = "1.0"

    @property
    def audit_id(self):
        return identifier(self)


@dataclass(frozen=True)
class Origin(JsonModel):
    group: str
    path: str
    line_number: int | None
    original_id: str
    origin_audit_id: str
    outcome: FlightOutcome


@dataclass(frozen=True)
class Case(JsonModel):
    configuration: AuditConfiguration
    origins: list[Origin]


@dataclass(frozen=True)
class ContactEvidence(JsonModel):
    time_s: float
    position_m: tuple[float, float, float]
    geom_id_pairs: list[tuple[int, int]]
    body_pairs: list[tuple[str, str]]
    signed_distance_m: list[float]


@dataclass(frozen=True)
class AuditReplay(JsonModel):
    audit_id: str
    result: FlightOutcome
    first_contact: ContactEvidence | None


class _ContactView:
    """Forward only contact reads to a native scratch state."""

    def __init__(self, live, fresh):
        self.live = live
        self.fresh = fresh

    @property
    def contact(self):
        return self.fresh.contact

    @property
    def ncon(self):
        return self.fresh.ncon

    def __getattr__(self, name):
        return getattr(self.live, name)


class FreshContacts:
    """Compute contacts at the integrated pose without changing the live plant."""

    def __init__(self, simulation):
        self.simulation = simulation
        self.mj = ensure_runtime()
        self.scratch = self.mj.MjData(simulation.model)
        self.signature = self.mj.mjtState.mjSTATE_INTEGRATION
        self.state = np.empty(self.mj.mj_stateSize(simulation.model, self.signature))
        self.data = _ContactView(simulation.data, self.scratch)
        self.first_contact: ContactEvidence | None = None
        self.floor = simulation.model.geom("floor").id
        self.gates = {simulation.model.body(f"gate{i}").id for i in range(6)}

    def __getattr__(self, name):
        return getattr(self.simulation, name)

    def step(self):
        sim, mj = self.simulation, self.mj
        sim.step()
        mj.mj_getState(sim.model, sim.data, self.state, self.signature)
        mj.mj_setState(sim.model, self.scratch, self.state, self.signature)
        mj.mj_forward(sim.model, self.scratch)
        if self.first_contact is None and self.scratch.ncon:
            self.first_contact = self._qualifying_contacts()

    def _qualifying_contacts(self):
        model = self.simulation.model
        geom_pairs, body_pairs, distances = [], [], []
        for contact in self.scratch.contact[:self.scratch.ncon]:
            geoms = (int(contact.geom1), int(contact.geom2))
            bodies = tuple(int(model.geom_bodyid[i]) for i in geoms)
            if self.gates.intersection(bodies) or (self.t > 2 and self.floor in geoms):
                geom_pairs.append(geoms)
                body_pairs.append(tuple(model.body(i).name for i in bodies))
                distances.append(float(contact.dist))
        if not geom_pairs:
            return None
        return ContactEvidence(float(self.t), tuple(map(float, self.data.qpos[:3])),
                               geom_pairs, body_pairs, distances)


def audit_flight(config: AuditConfiguration) -> AuditReplay:
    mj = ensure_runtime()
    pace = config.plan.reference_lap_time_s
    try:
        sim = create_sim(config.request, pace, plan=config.plan)
        apply_scenario(sim, config.scenario)
        wrapper = FreshContacts(sim)
    except mj.FatalError as exc:
        result = FlightOutcome(pace, False, None, None, 0., 0., "SIMULATOR_ERROR", str(exc), [])
        return AuditReplay(config.audit_id, result, None)
    result = run_flight(config.request, pace, plan=config.plan, simulation=wrapper)
    return AuditReplay(config.audit_id, result, wrapper.first_contact)


def _read_models(path, model):
    return [model.from_dict(row) for row in json.loads(path.read_text())]


def _origin(config, group, path, line_number, original, outcome):
    original_id = identifier(original)
    identity = sha256(f"{config.audit_id}:{original_id}".encode()).hexdigest()
    return Origin(group, str(path), line_number, original_id, identity, replace(outcome, trajectory=[]))


def _nominal_sources(source):
    nominal = Scenario("nominal", "nominal")
    for group, directory, expected in (("nominal_sweep", SWEEP_WINNERS, 16),
                                       ("refinements", REFINEMENT_WINNERS, 4)):
        paths = sorted((source / directory).glob("*/best_flight.json"))
        if len(paths) != expected:
            raise ValueError(f"expected {expected} archived flights in {directory}")
        for path in paths:
            artifact = load_flight(path)
            config = AuditConfiguration(artifact.request, selected_plan(artifact.request, artifact.result), nominal)
            origin = _origin(config, group, path.relative_to(source), None, artifact, artifact.outcome)
            yield config, origin


def _validation_sources(source):
    raw = source / VALIDATION
    plans = _read_models(raw / "frozen_plans.json", FrozenPlan)
    requests = {plan.plan_id: (plan.request, plan.plan) for plan in plans}
    scenarios = _read_models(raw / "scenarios.json", Scenario)
    yield from _successful_attempts(source, raw / "flights.jsonl", "frozen_validation", requests, scenarios)

    retiming = raw / "retiming_v1"
    nominal = _read_models(retiming / "frozen_plans.json", FrozenPlan)
    by_id = {p.plan_id: p.request for p in nominal}
    variants = _read_models(retiming / "variants.json", RetimingVariant)
    requests = {v.variant_id: (by_id[v.source_plan_id], v.plan) for v in variants}
    splits = json.loads((retiming / "scenarios.json").read_text())
    for split in ("training", "test"):
        scenarios = [Scenario.from_dict(row) for row in splits[split]]
        yield from _successful_attempts(source, retiming / f"{split}.jsonl", f"retiming_{split}", requests, scenarios)


def _successful_attempts(source, path, group, requests, scenarios):
    scenarios = {scenario.scenario_id: scenario for scenario in scenarios}
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            row = Attempt.from_json(line)
            if row.status != "success":
                continue
            request, plan = requests[row.plan_id]
            config = AuditConfiguration(request, plan, scenarios[row.scenario_id])
            origin = _origin(config, group, path.relative_to(source), number, row, row.outcome)
            yield config, origin


def load_cases(source: Path) -> list[Case]:
    cases = {}
    for series in (_nominal_sources(source), _validation_sources(source)):
        for config, origin in series:
            key = config.audit_id
            if key not in cases:
                cases[key] = Case(config, [])
            cases[key].origins.append(origin)
    return list(cases.values())


def compare(original: FlightOutcome, observed: FlightOutcome) -> dict:
    shared = min(len(original.gates_passed), len(observed.gates_passed))
    return {
        "success": observed.success,
        "failure_code": observed.failure_code,
        "original_gate_count": len(original.gates_passed),
        "observed_gate_count": len(observed.gates_passed),
        "same_gate_sequence": [idx for _, idx in original.gates_passed] == [idx for _, idx in observed.gates_passed],
        "max_shared_gate_crossing_delta_s": max(
            (abs(original.gates_passed[i][0] - observed.gates_passed[i][0]) for i in range(shared)), default=0.),
        "lap_time_delta_s": observed.lap_time_s - original.lap_time_s
        if observed.success and original.success else None,
        "lap_energy_delta_wh": observed.lap_energy_wh - original.lap_energy_wh
        if observed.success and original.success else None,
    }


def summarize(cases, replays):
    by_key = {replay.audit_id: replay for replay in replays}
    if len(by_key) != len(replays) or set(by_key) != {case.configuration.audit_id for case in cases}:
        raise ValueError("audit configurations and replays do not match")
    counts, changed = Counter(), []
    unknown_keys, lost_keys = set(), set()
    max_time = max_energy = max_gates = 0.
    for case in cases:
        replay = by_key[case.configuration.audit_id]
        for origin in case.origins:
            counts[origin.group] += 1
            diff = compare(origin.outcome, replay.result)
            if not diff["success"]:
                if diff["failure_code"] in INIT_FAILURES:
                    unknown_keys.add(replay.audit_id)
                else:
                    lost_keys.add(replay.audit_id)
            max_gates = max(max_gates, diff["max_shared_gate_crossing_delta_s"])
            if diff["success"]:
                max_time = max(max_time, abs(diff["lap_time_delta_s"]))
                max_energy = max(max_energy, abs(diff["lap_energy_delta_wh"]))
            if (not diff["success"] or not diff["same_gate_sequence"]
                    or (diff["lap_time_delta_s"] is not None and abs(diff["lap_time_delta_s"]) > 1e-8)
                    or (diff["lap_energy_delta_wh"] is not None and abs(diff["lap_energy_delta_wh"]) > 1e-10)):
                changed.append({"audit_id": replay.audit_id, "original_id": origin.original_id,
                                "origin_audit_id": origin.origin_audit_id,
                                "source_path": origin.path, "source_line": origin.line_number, **diff})
    return {"format": FORMAT, "source_successes": dict(counts), "source_success_count": sum(counts.values()),
            "distinct_audit_rollouts": len(replays), "known_successes_lost": len(lost_keys),
            "unknown_outcomes": len(unknown_keys), "max_abs_lap_time_delta_s": max_time,
            "max_abs_lap_energy_delta_wh": max_energy, "max_abs_shared_gate_crossing_delta_s": max_gates,
            "changed_source_outcomes": changed}


def _file_digest(path):
    return {"bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()}


def _source_inventory(source, cases):
    paths = {origin.path for case in cases for origin in case.origins}
    paths.update(str(VALIDATION / name) for name in (
        "frozen_plans.json", "scenarios.json", "retiming_v1/frozen_plans.json",
        "retiming_v1/variants.json", "retiming_v1/scenarios.json"))
    return {path: _file_digest(source / path) for path in sorted(paths)}


def _json_file(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _json_lines(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row.to_dict(), sort_keys=True, allow_nan=False) + "\n")


def run_audit(source: Path, output: Path, *, workers: int = 1):
    if workers < 1:
        raise ValueError("worker count must be positive")
    start = runtime_provenance()
    cases = load_cases(source)
    source_files = _source_inventory(source, cases)
    replays = []
    configurations = [case.configuration for case in cases]
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
    with pool as executor:
        outcomes = executor.map(audit_flight, configurations) if executor else map(audit_flight, configurations)
        for case, replay in zip(cases, outcomes, strict=True):
            replays.append(replay)
            if not replay.result.success:
                origin = case.origins[0]
                print(f"Archived success changed: {origin.path}:{origin.line_number} "
                      f"{replay.result.failure_code} at {replay.result.sim_time_s:.6f} s", flush=True)
    if _source_inventory(source, cases) != source_files:
        raise ValueError("source artifacts changed during the audit")
    summary = summarize(cases, replays)
    output.mkdir(parents=True, exist_ok=True)
    _json_lines(output / "cases.jsonl", cases)
    _json_lines(output / "replays.jsonl", replays)
    _json_file(output / "summary.json", summary)
    _json_file(output / "manifest.json", {
        "format": FORMAT, "workers": workers, "experiment_start": start, "experiment_end": runtime_provenance(),
        "source_files": source_files,
        "files": {name: _file_digest(output / name) for name in ("cases.jsonl", "replays.jsonl", "summary.json")},
        "audit_domain_sha256": sha256("\n".join(sorted(replay.audit_id for replay in replays)).encode()).hexdigest(),
        "audit_identity": "Rollouts deduplicated by complete request, flight plan, scenario and contact policy. "
                          "Each source audit identity combines its original hashed artifact/attempt and rollout IDs.",
    })
    return summary


def verify_audit(source: Path, output: Path):
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["format"] != FORMAT or manifest["files"].keys() != {"cases.jsonl", "replays.jsonl", "summary.json"}:
        raise ValueError("unexpected audit file inventory")
    for name, digest in manifest["files"].items():
        if _file_digest(output / name) != digest:
            raise ValueError(f"audit file mismatch: {name}")
    cases = [Case.from_json(line) for line in (output / "cases.jsonl").read_text().splitlines()]
    if _source_inventory(source, cases) != manifest["source_files"] or load_cases(source) != cases:
        raise ValueError("audit source digests or selected positive outcomes changed")
    replays = [AuditReplay.from_json(line) for line in (output / "replays.jsonl").read_text().splitlines()]
    fingerprint = sha256("\n".join(sorted(replay.audit_id for replay in replays)).encode()).hexdigest()
    if fingerprint != manifest["audit_domain_sha256"]:
        raise ValueError("audit domain digest mismatch")
    summary = summarize(cases, replays)
    if summary != json.loads((output / "summary.json").read_text()):
        raise ValueError("audit summary mismatch")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/race_collision_audit_v1"))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        if not args.verify:
            run_audit(args.source, args.output, workers=args.workers)
        summary = verify_audit(args.source, args.output)
        print(json.dumps(summary, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
