"""Versioned JSON contracts. Field suffixes specify units; all data are finite.

The JSON decoder rejects extra fields, incorrect types, and unsupported versions.
Constructors perform the same type and physical-domain checks as JSON decoding.
"""

from __future__ import annotations

import json
import math
import types
from dataclasses import asdict, dataclass, field, fields
from typing import Literal, Self, get_args, get_origin, get_type_hints

SCHEMA_VERSION = "1.0"


def _typed(value, annotation, path: str, *, decoding: bool = False):
    """Check the small set of types used here; rebuild nested models from JSON."""
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is types.UnionType:
        for option in args:
            try:
                return _typed(value, option, path, decoding=decoding)
            except ValueError:
                pass
    elif origin is Literal:
        if type(value) is str and value in args:
            return value
    elif origin is tuple:
        if isinstance(value, tuple) or (decoding and isinstance(value, list)):
            if len(value) == len(args):
                return tuple(_typed(v, t, path, decoding=decoding) for v, t in zip(value, args))
    elif origin is list:
        if type(value) is list:
            return [_typed(v, args[0], path, decoding=decoding) for v in value]
    elif origin is dict:
        if type(value) is dict:
            return {
                _typed(k, args[0], path, decoding=decoding):
                _typed(v, args[1], f"{path}.{k}", decoding=decoding)
                for k, v in value.items()
            }
    elif isinstance(annotation, type) and issubclass(annotation, JsonModel):
        if isinstance(value, annotation):
            value.__post_init__()
            return value
        if decoding and type(value) is dict:
            return annotation.from_dict(value)
    elif annotation is float:
        if type(value) in (float, int) and math.isfinite(value):
            return float(value)
    elif annotation in (str, int, bool, type(None)):
        if type(value) is annotation:
            return value
    raise ValueError(f"{path}: invalid value {value!r} for {annotation}")


def _positive(name: str, value: float, *, zero_ok: bool = False) -> None:
    if value < 0 or (value == 0 and not zero_ok):
        raise ValueError(f"{name} must be {'nonnegative' if zero_ok else 'positive'}")


class JsonModel:
    def __post_init__(self) -> None:
        for name, annotation in get_type_hints(type(self)).items():
            _typed(getattr(self, name), annotation, name)
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, str) and not value.strip():
                raise ValueError(f"{item.name} must not be blank")
        if hasattr(self, "schema_version") and self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {self.schema_version}")

    def to_dict(self) -> dict:
        self.__post_init__()  # Also catches invalid mutations inside mapping fields.
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        if type(data) is not dict:
            raise ValueError(f"{cls.__name__} must be an object")
        hints = get_type_hints(cls)
        unknown = data.keys() - hints.keys()
        if unknown:
            raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
        if "schema_version" in hints and "schema_version" not in data:
            raise ValueError("schema_version is required on the wire")
        try:
            return cls(**{k: _typed(v, hints[k], k, decoding=True) for k, v in data.items()})
        except TypeError as exc:
            raise ValueError(f"malformed {cls.__name__}: {exc}") from exc

    @classmethod
    def from_json(cls, text: str) -> Self:
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class CandidateDesign(JsonModel):
    propulsion_pair_id: str
    battery_id: str
    frame_id: str


@dataclass(frozen=True)
class MissionSpec(JsonModel):
    task_id: str
    environment_id: str
    path_length_m: float = 1000.0
    payload_mass_kg: float = 0.05
    max_cost_usd: float = 500.0
    max_mass_kg: float = 2.0
    min_thrust_to_weight: float = 1.2
    energy_reserve_fraction: float = 0.1
    max_time_s: float = 180.0

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("path_length_m", "max_cost_usd", "max_mass_kg", "max_time_s"):
            _positive(name, getattr(self, name))
        _positive("payload_mass_kg", self.payload_mass_kg, zero_ok=True)
        if self.min_thrust_to_weight < 1:
            raise ValueError("min_thrust_to_weight must be at least 1")
        if not 0 <= self.energy_reserve_fraction < 1:
            raise ValueError("energy_reserve_fraction must be in [0, 1)")


@dataclass(frozen=True)
class ResolvedVehicle(JsonModel):
    components: CandidateDesign
    total_mass_kg: float
    payload_mass_kg: float
    inertia_diagonal_kg_m2: tuple[float, float, float]
    total_max_thrust_n: float
    battery_energy_wh: float
    nominal_voltage_v: float
    battery_max_current_a: float
    propulsion_max_power_w: float
    arm_length_m: float
    propeller_diameter_m: float
    avionics_mass_kg: float
    avionics_power_w: float
    cost_breakdown_usd: dict[str, float]
    model_version: str = "synthetic-fixture-v1"
    topology: Literal["quad_x"] = "quad_x"
    rotor_count: int = 4

    @property
    def cost_usd(self) -> float:
        return sum(self.cost_breakdown_usd.values())

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.rotor_count != 4:
            raise ValueError("v1 requires four identical rotors")
        for name in (
            "total_mass_kg", "total_max_thrust_n", "battery_energy_wh",
            "nominal_voltage_v", "battery_max_current_a", "propulsion_max_power_w",
            "arm_length_m", "propeller_diameter_m",
        ):
            _positive(name, getattr(self, name))
        for name in ("payload_mass_kg", "avionics_mass_kg", "avionics_power_w"):
            _positive(name, getattr(self, name), zero_ok=True)
        if self.total_mass_kg <= self.payload_mass_kg + self.avionics_mass_kg:
            raise ValueError("total_mass_kg must include positive hardware mass")
        for moment in self.inertia_diagonal_kg_m2:
            _positive("inertia_diagonal_kg_m2", moment)
        moments = self.inertia_diagonal_kg_m2
        if 2 * max(moments) > sum(moments) + 1e-12:
            raise ValueError("inertia moments violate the triangle inequality")
        if self.propeller_diameter_m > math.sqrt(2) * self.arm_length_m:
            raise ValueError("adjacent propellers overlap in the X configuration")
        if not self.cost_breakdown_usd:
            raise ValueError("cost_breakdown_usd must not be empty")
        for name, value in self.cost_breakdown_usd.items():
            if not name.strip():
                raise ValueError("cost breakdown labels must not be blank")
            _positive(name, value, zero_ok=True)


@dataclass(frozen=True)
class EvaluationRequest(JsonModel):
    vehicle: ResolvedVehicle
    mission: MissionSpec
    seed: int = 0
    backend: str = "mock-v1"
    fidelity: str = "synthetic"
    inner_loop_settings: dict[str, float | str | bool] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if self.vehicle.payload_mass_kg != self.mission.payload_mass_kg:
            raise ValueError("vehicle must be rebuilt for the mission payload_mass_kg")


@dataclass(frozen=True)
class Metrics(JsonModel):
    cost_usd: float
    mass_kg: float
    success: bool
    time_s: float | None = None
    energy_wh: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _positive("cost_usd", self.cost_usd, zero_ok=True)
        _positive("mass_kg", self.mass_kg)
        for name in ("time_s", "energy_wh"):
            if getattr(self, name) is not None:
                _positive(name, getattr(self, name), zero_ok=True)
        if self.success and (self.time_s is None or self.energy_wh is None):
            raise ValueError("successful missions require time_s and energy_wh")


@dataclass(frozen=True)
class Provenance(JsonModel):
    candidate_id: str
    request_id: str
    task_id: str
    environment_id: str
    seed: int
    backend: str
    fidelity: str
    vehicle_model_version: str
    inner_loop_settings: dict[str, float | str | bool]
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")


@dataclass(frozen=True)
class EvaluationResult(JsonModel):
    status: Literal["ok", "infeasible", "timeout", "failed"]
    metrics: Metrics
    constraint_violations: dict[str, float]
    provenance: Provenance
    failure_code: str | None = None
    failure_message: str | None = None
    diagnostics: dict[str, str] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        super().__post_init__()
        if any(not key.strip() for key in self.constraint_violations):
            raise ValueError("constraint names must not be blank")
        violated = any(value > 0 for value in self.constraint_violations.values())
        if self.metrics.success:
            if self.status != "ok" or violated or self.failure_code or self.failure_message:
                raise ValueError("successful mission must be ok, feasible, and have no failure")
        elif not self.failure_code or not self.failure_message:
            raise ValueError("unsuccessful results require failure_code and failure_message")
        if self.status == "infeasible" and not violated:
            raise ValueError("infeasible results require a positive constraint violation")
        if self.status == "ok" and (self.metrics.time_s is None or self.metrics.energy_wh is None):
            raise ValueError("completed evaluations require time_s and energy_wh")
