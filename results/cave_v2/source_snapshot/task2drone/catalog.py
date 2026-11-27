"""Shared component records, synthetic fixtures and the vehicle builder.

Each propulsion unit includes ONE motor, propeller, and matching ESC. All
mass/cost/power values for that unit are multiplied by four during assembly.
The separate bench module supplies manufacturer-informed records using these
same types. The legacy SyntheticCatalog name is retained for callers.
"""

from dataclasses import dataclass, fields
import math

from .models import CandidateDesign, JsonModel, MissionSpec, ResolvedVehicle, _positive


class _SyntheticPart(JsonModel):
    def __post_init__(self) -> None:
        super().__post_init__()
        for item in fields(self):
            _positive(item.name, getattr(self, item.name))


@dataclass(frozen=True)
class PropulsionPair(_SyntheticPart):
    unit_mass_kg: float
    unit_cost_usd: float
    unit_max_thrust_n: float
    unit_max_power_w: float
    propeller_diameter_m: float
    min_voltage_v: float
    max_voltage_v: float

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.min_voltage_v > self.max_voltage_v:
            raise ValueError("min_voltage_v must not exceed max_voltage_v")


@dataclass(frozen=True)
class Battery(_SyntheticPart):
    mass_kg: float
    cost_usd: float
    energy_wh: float
    nominal_voltage_v: float
    max_current_a: float


@dataclass(frozen=True)
class Frame(_SyntheticPart):
    mass_kg: float
    cost_usd: float
    arm_length_m: float  # Center to rotor; not motor-to-motor wheelbase.


@dataclass(frozen=True)
class SyntheticCatalog(JsonModel):
    propulsion_pairs: dict[str, PropulsionPair]
    batteries: dict[str, Battery]
    frames: dict[str, Frame]
    catalog_id: str = "synthetic-tiny-v1"
    vehicle_model_version: str = "synthetic-fixture-v1"

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("propulsion_pairs", "batteries", "frames"):
            entries = getattr(self, name)
            if not entries or any(not key.strip() for key in entries):
                raise ValueError(f"{name} must contain nonblank component IDs")


def synthetic_catalog() -> SyntheticCatalog:
    return SyntheticCatalog(
        propulsion_pairs={
            "pair_eco": PropulsionPair(0.075, 35.0, 4.0, 130.0, 0.127, 14.0, 17.0),
            "pair_sport": PropulsionPair(0.105, 55.0, 7.0, 225.0, 0.1524, 14.0, 23.0),
        },
        batteries={
            "battery_4s": Battery(0.30, 65.0, 40.0, 14.8, 75.0),
            "battery_6s": Battery(0.48, 100.0, 65.0, 22.2, 60.0),
        },
        frames={
            "frame_small": Frame(0.19, 50.0, 0.13),
            "frame_large": Frame(0.30, 75.0, 0.18),
        },
    )


def study_catalog() -> SyntheticCatalog:
    """64 categorical combinations for search experiments; all synthetic.

    Includes voltage/clearance incompatibilities, short/light and long/heavy
    batteries, and budget/thrust tradeoffs. Keep the tiny seam fixture unchanged.
    """
    tiny = synthetic_catalog()
    return SyntheticCatalog(
        propulsion_pairs={
            **tiny.propulsion_pairs,
            "pair_sprint": PropulsionPair(0.13, 78.0, 10.0, 350.0, 0.2032, 20.0, 26.0),
            "pair_endurance": PropulsionPair(0.085, 48.0, 5.5, 170.0, 0.1778, 14.0, 26.0),
        },
        batteries={
            **tiny.batteries,
            "battery_light": Battery(0.18, 45.0, 14.0, 14.8, 45.0),
            "battery_endurance": Battery(0.72, 150.0, 110.0, 22.2, 85.0),
        },
        frames={
            **tiny.frames,
            "frame_micro": Frame(0.14, 35.0, 0.10),
            "frame_race": Frame(0.22, 110.0, 0.16),
        },
        catalog_id="synthetic-study-v1",
    )


def flight_catalog() -> SyntheticCatalog:
    """Eight synthetic racing configurations sized for Alan's gate demo.

    Mass/cost include four motor+prop+ESC units and the builder's fixed avionics.
    These illustrative values are not measured manufacturer specifications.
    """
    return SyntheticCatalog(
        propulsion_pairs={
            "pair_5in": PropulsionPair(0.045, 45.0, 9.0, 180.0, 0.127, 14.0, 17.0),
            "pair_6in": PropulsionPair(0.060, 60.0, 12.0, 260.0, 0.1524, 14.0, 17.0),
        },
        batteries={
            "battery_light": Battery(0.18, 45.0, 22.2, 14.8, 90.0),
            "battery_long": Battery(0.30, 70.0, 44.4, 14.8, 110.0),
        },
        frames={
            "frame_compact": Frame(0.12, 60.0, 0.12),
            "frame_wide": Frame(0.18, 80.0, 0.16),
        },
        catalog_id="synthetic-mujoco-racing-v1",
    )


class BuildError(ValueError):
    """Invalid IDs/assembly are input errors, before any simulator invocation."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def build_vehicle(
    candidate: CandidateDesign, mission: MissionSpec, catalog: SyntheticCatalog
) -> ResolvedVehicle:
    candidate.__post_init__()
    mission.__post_init__()
    selections = (
        ("propulsion_pair_id", candidate.propulsion_pair_id, catalog.propulsion_pairs),
        ("battery_id", candidate.battery_id, catalog.batteries),
        ("frame_id", candidate.frame_id, catalog.frames),
    )
    for name, component_id, entries in selections:
        if component_id not in entries:
            raise BuildError("UNKNOWN_COMPONENT", f"unknown {name}: {component_id!r}")
    pair = catalog.propulsion_pairs[candidate.propulsion_pair_id]
    battery = catalog.batteries[candidate.battery_id]
    frame = catalog.frames[candidate.frame_id]
    if not pair.min_voltage_v <= battery.nominal_voltage_v <= pair.max_voltage_v:
        raise BuildError("INCOMPATIBLE_VOLTAGE", "battery voltage is outside the propulsion/ESC range")
    if pair.propeller_diameter_m > math.sqrt(2) * frame.arm_length_m:
        raise BuildError("PROPELLER_CLEARANCE", "adjacent rotor disks would overlap")

    # Fixed compute/sensor bundle includes mass, power, and cost, with no sensing
    # behavior. Mission payload is a centered passive mass (no cost/power).
    avionics_mass_kg, avionics_power_w, avionics_cost_usd = 0.12, 8.0, 40.0
    mass = 4 * pair.unit_mass_kg + battery.mass_kg + frame.mass_kg + avionics_mass_kg + mission.payload_mass_kg
    # Toy inertia: four point propulsion masses at the arm ends, plus a central
    # lump represented as an isotropic radius-0.04 m body. COM is body origin.
    central_mass = mass - 4 * pair.unit_mass_kg
    central_moment = central_mass * 0.04**2
    roll_pitch = 2 * pair.unit_mass_kg * frame.arm_length_m**2 + central_moment
    yaw = 4 * pair.unit_mass_kg * frame.arm_length_m**2 + central_moment
    return ResolvedVehicle(
        model_version=catalog.vehicle_model_version,
        components=candidate,
        total_mass_kg=mass,
        payload_mass_kg=mission.payload_mass_kg,
        inertia_diagonal_kg_m2=(roll_pitch, roll_pitch, yaw),
        total_max_thrust_n=4 * pair.unit_max_thrust_n,
        battery_energy_wh=battery.energy_wh,
        nominal_voltage_v=battery.nominal_voltage_v,
        battery_max_current_a=battery.max_current_a,
        propulsion_max_power_w=4 * pair.unit_max_power_w,
        arm_length_m=frame.arm_length_m,
        propeller_diameter_m=pair.propeller_diameter_m,
        avionics_mass_kg=avionics_mass_kg,
        avionics_power_w=avionics_power_w,
        cost_breakdown_usd={
            "four_motor_prop_esc_units": 4 * pair.unit_cost_usd,
            "battery": battery.cost_usd,
            "frame": frame.cost_usd,
            "fixed_avionics": avionics_cost_usd,
        },
    )
