"""Deterministic toy racing evaluation, NOT validated flight physics."""

from .models import EvaluationRequest, EvaluationResult, Metrics
from .feasibility import static_violations
from .provenance import provenance


class MockTaskEvaluator:
    """No randomness, network, wall-clock fields, or real simulation.

    Supports task_id='racing', backend='mock-v1', fidelity='synthetic', and the
    optional setting speed_scale in (0, 1]. Other settings are rejected explicitly.
    The seed is retained in provenance but does not affect this deterministic toy.
    """

    def evaluate(self, request: EvaluationRequest) -> EvaluationResult:
        request.__post_init__()
        if (request.backend, request.fidelity, request.mission.task_id) != ("mock-v1", "synthetic", "racing"):
            raise ValueError("mock supports only mock-v1 / synthetic / racing requests")
        if request.inner_loop_settings.keys() - {"speed_scale"}:
            raise ValueError("mock supports only the speed_scale inner-loop setting")
        speed_scale = request.inner_loop_settings.get("speed_scale", 1.0)
        if type(speed_scale) not in (float, int) or not 0 < speed_scale <= 1:
            raise ValueError("speed_scale must be a number in (0, 1]")

        v, m = request.vehicle, request.mission
        source = provenance(request)
        twr = v.total_max_thrust_n / (v.total_mass_kg * 9.80665)
        # All residuals g(x) <= 0 mean feasible. Prefixes distinguish checks that
        # need no task evaluation from those produced by the toy mission model.
        violations = static_violations(v, m)
        diagnostics = {"model": "Synthetic illustrative data and toy equations; not real UAV performance."}
        positive = [name for name, residual in violations.items() if residual > 0]
        if positive:
            return EvaluationResult(
                status="infeasible", metrics=Metrics(v.cost_usd, v.total_mass_kg, False),
                constraint_violations=violations, provenance=source,
                failure_code="STATIC_CONSTRAINT_VIOLATION",
                failure_message="Static limits exceeded: " + ", ".join(positive),
                diagnostics=diagnostics,
            )

        speed_m_s = speed_scale * (8.0 + 2.0 * (twr - 1.0)) / (1.0 + 2.0 * v.arm_length_m)
        time_s = m.path_length_m / speed_m_s
        power_w = v.avionics_power_w + 100.0 * v.total_mass_kg + 0.8 * speed_m_s**2
        energy_wh = power_w * time_s / 3600.0
        violations.update({
            "mission.energy_wh": energy_wh - v.battery_energy_wh * (1.0 - m.energy_reserve_fraction),
            "mission.time_s": time_s - m.max_time_s,
            "mission.power_w": power_w - min(
                v.propulsion_max_power_w + v.avionics_power_w,
                v.nominal_voltage_v * v.battery_max_current_a,
            ),
        })
        positive = [name for name, residual in violations.items() if residual > 0]
        # 'ok' means computation completed, independently of mission success.
        return EvaluationResult(
            status="ok",
            metrics=Metrics(v.cost_usd, v.total_mass_kg, not positive, time_s, energy_wh),
            constraint_violations=violations, provenance=source,
            failure_code="MISSION_CONSTRAINT_VIOLATION" if positive else None,
            failure_message="Mission limits exceeded: " + ", ".join(positive) if positive else None,
            diagnostics=diagnostics,
        )
