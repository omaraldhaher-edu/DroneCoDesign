"""Cheap, backend-independent checks; g(x) <= 0 means feasible."""

from .models import EvaluationRequest, EvaluationResult, Metrics, MissionSpec, ResolvedVehicle
from .provenance import provenance


def static_violations(vehicle: ResolvedVehicle, mission: MissionSpec) -> dict[str, float]:
    return {
        "static.cost_usd": vehicle.cost_usd - mission.max_cost_usd,
        "static.mass_kg": vehicle.total_mass_kg - mission.max_mass_kg,
        "static.thrust_to_weight": mission.min_thrust_to_weight
        - vehicle.total_max_thrust_n / (vehicle.total_mass_kg * 9.80665),
        "static.supply_power_w": vehicle.propulsion_max_power_w + vehicle.avionics_power_w
        - vehicle.nominal_voltage_v * vehicle.battery_max_current_a,
    }


def screen(request: EvaluationRequest) -> EvaluationResult | None:
    residuals = static_violations(request.vehicle, request.mission)
    positive = [key for key, value in residuals.items() if value > 0]
    if not positive:
        return None
    return EvaluationResult(
        status="infeasible",
        metrics=Metrics(request.vehicle.cost_usd, request.vehicle.total_mass_kg, False),
        constraint_violations=residuals, provenance=provenance(request),
        failure_code="STATIC_CONSTRAINT_VIOLATION",
        failure_message="Static limits exceeded: " + ", ".join(positive),
        diagnostics={"stage": "outer_static_screen"},
    )


def violation_scales(vehicle: ResolvedVehicle, mission: MissionSpec) -> dict[str, float]:
    """Dimensionless ranking residuals, without summing incompatible raw units."""
    return {
        "static.cost_usd": mission.max_cost_usd,
        "static.mass_kg": mission.max_mass_kg,
        "static.thrust_to_weight": mission.min_thrust_to_weight,
        "static.supply_power_w": vehicle.nominal_voltage_v * vehicle.battery_max_current_a,
        "mission.energy_wh": vehicle.battery_energy_wh * (1 - mission.energy_reserve_fraction),
        "mission.time_s": mission.max_time_s,
        "mission.power_w": min(vehicle.propulsion_max_power_w + vehicle.avionics_power_w,
                                vehicle.nominal_voltage_v * vehicle.battery_max_current_a),
    }
