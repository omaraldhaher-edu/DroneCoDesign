"""Reproducible bounded joint tuning, independent of the simulator implementation."""

from dataclasses import dataclass, field
import math
import random
from typing import Callable, Literal

from .models import JsonModel


@dataclass(frozen=True)
class FlightPlan(JsonModel):
    reference_lap_time_s: float = 8.
    kp: float = 16.
    kd: float = 8.
    k_att: float = 12.
    k_rate_rp: float = 28.
    k_rate_yaw: float = 12.
    feedforward_scale: float = 1.
    gate_slowdown: float = .3
    corner_contraction: float = 0.

    def __post_init__(self):
        super().__post_init__()
        if any(getattr(self, name) <= 0 for name in
               ("reference_lap_time_s", "kp", "kd", "k_att", "k_rate_rp", "k_rate_yaw")):
            raise ValueError("plan durations and gains must be positive")
        if not 0 <= self.feedforward_scale <= 1 or not 0 <= self.gate_slowdown <= .65:
            raise ValueError("feedforward/slowdown outside bounded plan family")
        if not -.08 <= self.corner_contraction <= .12:
            raise ValueError("path contraction outside bounded plan family")

    @classmethod
    def legacy(cls, pace: float):
        return cls(pace, 6., 4., 9., 28., 12., 0., 0., 0.)


@dataclass(frozen=True)
class InnerSettings(JsonModel):
    rollout_budget: int = 32
    min_lap_time_s: float = 3.
    max_lap_time_s: float = 16.
    max_wall_time_s: float = 180.
    optimizer_seed: int = 0
    objective: Literal["time_s", "energy_wh"] = "time_s"

    def __post_init__(self):
        super().__post_init__()
        if not 12 <= self.rollout_budget <= 256:
            raise ValueError("rollout_budget must be from 12 to 256")
        if not 2 <= self.min_lap_time_s <= self.max_lap_time_s <= 25:
            raise ValueError("lap time bounds must satisfy 2 <= min <= max <= 25")
        if self.max_wall_time_s <= 0 or not 0 <= self.optimizer_seed < 2**53:
            raise ValueError("wall time must be positive; seed must be an exactly representable integer in [0, 2**53)")

    @classmethod
    def from_flat(cls, settings):
        # The stable request contract encodes flat numeric settings as floats.
        # Restore only mathematically integral budget/seed values, not fractions.
        values = dict(settings)
        for key in ("rollout_budget", "optimizer_seed"):
            value = values.get(key)
            if type(value) is float and value.is_integer():
                values[key] = int(value)
        return cls.from_dict(values)

    @property
    def bounds(self):
        return ((self.min_lap_time_s, self.max_lap_time_s), (2., 6.), (.65, 1.5),
                (6., 20.), (0., .65), (-.08, .12))


@dataclass(frozen=True)
class PlanScore(JsonModel):
    success: bool
    time_s: float | None
    energy_wh: float | None
    gates_passed: int
    tracking_error_m: float
    known: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.gates_passed < 0 or self.tracking_error_m < 0:
            raise ValueError("progress and tracking error must be nonnegative")
        if any(value is not None and value < 0 for value in (self.time_s, self.energy_wh)):
            raise ValueError("plan time and energy must be nonnegative")
        if self.success and (not self.known or self.time_s is None or self.energy_wh is None):
            raise ValueError("successful plan requires known time and energy")

    def rank(self, objective):
        if not self.known:
            return (2, 0., 0.)
        if self.success:
            return (0, getattr(self, objective), self.tracking_error_m)
        return (1, -self.gates_passed, self.tracking_error_m)


@dataclass(frozen=True)
class InnerTrial(JsonModel):
    plan: FlightPlan
    score: PlanScore


@dataclass(frozen=True)
class InnerSearch(JsonModel):
    settings: InnerSettings
    trials: list[InnerTrial] = field(default_factory=list)
    incumbents: list[float | None] = field(default_factory=list)

    @property
    def best(self):
        good = [trial for trial in self.trials if trial.score.success and trial.score.known]
        return min(good, key=lambda trial: trial.score.rank(self.settings.objective), default=None)

    @property
    def completed(self):
        return len(self.trials) == self.settings.rollout_budget and all(t.score.known for t in self.trials)


def _coordinates(plan, settings):
    frequency = math.sqrt(plan.kp)
    values = (plan.reference_lap_time_s, frequency, plan.kd / (2 * frequency),
              plan.k_att, plan.gate_slowdown, plan.corner_contraction)
    return [min(1., max(0., (value-lo)/(hi-lo))) if hi > lo else 0.
            for value, (lo, hi) in zip(values, settings.bounds)]


def _plan(coordinates, settings):
    pace, frequency, damping, att, slowdown, contraction = [lo + min(1., max(0., u))*(hi-lo)
                                                           for u, (lo, hi) in zip(coordinates, settings.bounds)]
    return FlightPlan(pace, frequency**2, 2*damping*frequency, att,
                      gate_slowdown=slowdown, corner_contraction=contraction)


def optimize_plans(evaluate: Callable[[FlightPlan], PlanScore], settings: InnerSettings) -> InnerSearch:
    """Legacy anchors + bounded coordinate pattern search with seeded restarts.

    Same algorithm/bounds/cap for every vehicle. A local parameterized search;
    no global continuous optimum or monotone feasibility in pace is assumed.
    """
    settings.__post_init__()
    trials, incumbents, seen = [], [], set()
    rng = random.Random(settings.optimizer_seed)

    def visit(plan):
        score = evaluate(plan)
        score.__post_init__()
        trials.append(InnerTrial(plan, score))
        seen.add(plan.to_json())
        values = [getattr(t.score, settings.objective) for t in trials if t.score.success and t.score.known]
        incumbents.append(min(values) if values else None)
        return score.known

    def clamp(pace):
        return min(settings.max_lap_time_s, max(settings.min_lap_time_s, pace))

    anchors = [FlightPlan.legacy(float(pace)) for pace in (16, 14, 12, 10, 8, 6)
               if settings.min_lap_time_s <= pace <= settings.max_lap_time_s]
    anchors += [FlightPlan(clamp(pace)) for pace in (8., 6., 4.)]
    for plan in anchors:
        if plan.to_json() not in seen and len(trials) < settings.rollout_budget:
            if not visit(plan):
                return InnerSearch(settings, trials, incumbents)
    steps = [.18] * 6
    pair = 0
    schedule = (0, 1, 0, 2, 0, 3, 0, 4, 0, 5)
    while len(trials) < settings.rollout_budget:
        current = min(trials, key=lambda trial: trial.score.rank(settings.objective))
        before = current.score.rank(settings.objective)
        center = _coordinates(current.plan, settings)
        dimension = schedule[pair % len(schedule)]
        for sign in (-1, 1):
            if len(trials) >= settings.rollout_budget:
                break
            values = list(center)
            values[dimension] += sign * steps[dimension]
            candidate = _plan(values, settings)
            attempts = 0
            while candidate.to_json() in seen:
                attempts += 1
                candidate = _plan([rng.random() if attempts > 8 else min(1., max(0., u + rng.uniform(-step, step)))
                                   for u, step in zip(center, steps)], settings)
            if not visit(candidate):
                return InnerSearch(settings, trials, incumbents)
        after = min(t.score.rank(settings.objective) for t in trials)
        if after >= before:
            steps[dimension] = max(.008, steps[dimension] / 2)
        pair += 1
    return InnerSearch(settings, trials, incumbents)
