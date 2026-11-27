"""Pinned manufacturer static tests plus explicitly estimated assembly parts.

No network at runtime. This is a bench-informed model, not a calibrated flight
model. See docs/hardware_catalog.md for provenance, equations and limitations.
"""

import hashlib
import json
import math
from functools import lru_cache

from .catalog import Battery, Frame, PropulsionPair, SyntheticCatalog
from .models import ResolvedVehicle

_EMAX = "https://cdn.shopify.com/s/files/1/0469/7358/3518/files/"


def bench_manifest() -> dict:
    """Return a fresh, serializable snapshot; changes alter the model identity."""
    return {
        "dataset": "emax-tattu-static-v1", "retrieved_on": "2026-11-27",
        "bench_voltage_v": 25.2, "operating_voltage_v": 22.2,
        "propulsion_pairs": {
            "emax_2207_1700_hq5543": {
                "motor": "EMAX ECO II 2207 1700KV", "prop": "HQ 5.5x4x3",
                "motor_mass_kg": .0334, "motor_price_usd": 12.99,
                "diameter_m": .1397, "prop_mass_kg_estimate": .006,
                "prop_price_usd_estimate": 1.50,
                "thrust_g_current_a": [[300, 2.6], [500, 4.9], [700, 7.9], [1980, 35.8]],
                "test_source": _EMAX + "1-ECOII2207-1700KV_25.2V_V1.0_-01.jpg?v=1602852086",
                "motor_source": "https://shop.emaxmodel.com/products/emax-eco-ii-series-2207-3-6s-1700kv-1900kv-2400kv-brushless-motor-for-rc-drone-fpv-racing",
                "price_source": "https://shop.emax-usa.com/products/eco-ii-2207-brushless-motor-1700kv-1900kv-2400kv",
            },
            "emax_2207_1900_dal5046": {
                "motor": "EMAX ECO II 2207 1900KV", "prop": "DALPROP Cyclone 5046",
                "motor_mass_kg": .0336, "motor_price_usd": 12.99,
                "diameter_m": .127, "prop_mass_kg_estimate": .006,
                "prop_price_usd_estimate": 1.50,
                "thrust_g_current_a": [[300, 2.8], [500, 5.5], [700, 8.9], [2020, 40.6]],
                "test_source": _EMAX + "2-ECOII2207-1900KV_25.2V_V1.0_-01.jpg?v=1602852086",
                "motor_source": "https://shop.emaxmodel.com/products/emax-eco-ii-series-2207-3-6s-1700kv-1900kv-2400kv-brushless-motor-for-rc-drone-fpv-racing",
                "price_source": "https://shop.emax-usa.com/products/eco-ii-2207-brushless-motor-1700kv-1900kv-2400kv",
            },
            "emax_2807_1300_hq743": {
                "motor": "EMAX ECO II 2807 1300KV", "prop": "HQ 7x4x3",
                "motor_mass_kg": .0476, "motor_price_usd": 19.49,
                "diameter_m": .1778, "prop_mass_kg_estimate": .010,
                "prop_price_usd_estimate": 2.50,
                "thrust_g_current_a": [[300, 2.2], [500, 4.2], [700, 6.5],
                                       [900, 9.4], [1100, 13.4], [2640, 51.2]],
                "test_source": _EMAX + "7-ECOII-2807-1300KV_25.2V_V1.0_-03.jpg?v=1602852152",
                "motor_source": "https://shop.emax-usa.com/products/eco-ii-2807-brushless-motor-1300kv-1500kv-1700kv",
                "price_source": "https://shop.emax-usa.com/products/eco-ii-2807-brushless-motor-1300kv-1500kv-1700kv",
            },
        },
        "batteries": {
            "tattu_1050_6s": {
                "sku": "TAA10506S13X6", "capacity_ah": 1.05, "c_rating": 130,
                "mass_kg": .180, "mass_tolerance_kg": .020, "price_usd": 33.99,
                "source": "https://www.genstattu.com/ta-rl4-130c-1050-6s1p",
            },
            "tattu_1300_6s": {
                "sku": "TAA13006S16ST", "capacity_ah": 1.30, "c_rating": 160,
                "mass_kg": .203, "mass_tolerance_kg": .005, "price_usd": 35.99,
                "source": "https://genstattu.com/blog/the-allnew-tattu-rline-version-6-0-a-bold-leap-in-fpv-battery-evolution/",
                "price_source": "https://www.genstattu.com/tattu-r-line-version-6-0-batteries/",
            },
            "tattu_2200_6s": {
                "sku": "TAA22006S15X6", "capacity_ah": 2.20, "c_rating": 150,
                "mass_kg": .346, "mass_tolerance_kg": .020, "price_usd": 45.99,
                "source": "https://genstattu.com/tattu-r-line-version-5-0-2200mah-6s-150c-22-2v-lipo-battery-pack-with-xt60-plug/",
            },
        },
        "frames_estimated": {
            "estimated_5in": {"mass_kg": .10, "cost_usd": 45., "arm_length_m": .105},
            "estimated_6in": {"mass_kg": .14, "cost_usd": 60., "arm_length_m": .120},
            "estimated_7in": {"mass_kg": .20, "cost_usd": 80., "arm_length_m": .150},
        },
        "assumptions": {
            "esc_and_leads_mass_kg_per_rotor": .012,
            "esc_cost_usd_per_rotor": 7.50,
            "electrical": "Nominal voltage fixed; T scales V^2, P scales V^3; sparse linear interpolation incl. assumed (0,0). Full-power supply rejection; no derating.",
            "battery": "Wh=Ah*22.2; cell current rating=Ah*C. C is an unvalidated manufacturer rating, not connector/harness capability. No burst rating used.",
            "assembly": "Prop/ESC/frame values estimated; motor masses exclude leads; fixed avionics 120g/8W/$40. Centered payload; approximate inertia, drag, torque and motor lag.",
            "pricing": "Regular displayed US prices, 2026-11-27 snapshot; exclude discounts, tax, shipping. Stock/fit/electrical certification unverified.",
            "fidelity": "Manufacturer static bench-informed estimates; no in-flight power/voltage/thermal/drag validation.",
        },
    }


def _version(data: dict) -> str:
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return "manufacturer-static-v1:" + digest


def _curve(data: dict, pair_id: str) -> list[tuple[float, float]]:
    ratio = data["operating_voltage_v"] / data["bench_voltage_v"]
    return [(0., 0.)] + [(grams / 1000 * 9.80665 * ratio**2,
                          data["bench_voltage_v"] * amps * ratio**3)
                         for grams, amps in data["propulsion_pairs"][pair_id]["thrust_g_current_a"]]


def bench_catalog() -> SyntheticCatalog:
    """Legacy catalog type also holds real-data records; fixtures stay unchanged."""
    data = bench_manifest()
    assumptions = data["assumptions"]
    pairs = {}
    for key, part in data["propulsion_pairs"].items():
        thrust, power = _curve(data, key)[-1]
        pairs[key] = PropulsionPair(
            part["motor_mass_kg"] + part["prop_mass_kg_estimate"] + assumptions["esc_and_leads_mass_kg_per_rotor"],
            part["motor_price_usd"] + part["prop_price_usd_estimate"] + assumptions["esc_cost_usd_per_rotor"],
            thrust, power, part["diameter_m"], 22.2, 22.2,
        )
    return SyntheticCatalog(
        propulsion_pairs=pairs,
        batteries={key: Battery(part["mass_kg"], part["price_usd"], part["capacity_ah"] * 22.2,
                                22.2, part["capacity_ah"] * part["c_rating"])
                   for key, part in data["batteries"].items()},
        frames={key: Frame(**part) for key, part in data["frames_estimated"].items()},
        catalog_id="emax-tattu-bench-v1", vehicle_model_version=_version(data),
    )


@lru_cache(maxsize=1)
def _profiles():
    data = bench_manifest()
    return _version(data), data["operating_voltage_v"], {
        key: _curve(data, key) for key in data["propulsion_pairs"]}


def has_bench_propulsion(vehicle: ResolvedVehicle) -> bool:
    return vehicle.components.propulsion_pair_id in _profiles()[2]


def bench_power_w(vehicle: ResolvedVehicle, rotor_thrusts) -> float:
    """Piecewise-linear electrical power at actual rotor thrust; no peak overshoot."""
    version, voltage, curves = _profiles()
    if vehicle.model_version != version:
        raise ValueError("unsupported bench profile version; install the pinned dataset")
    pair_id = vehicle.components.propulsion_pair_id
    if pair_id not in curves:
        raise ValueError("unknown bench propulsion profile")
    points = curves[pair_id]
    if (not math.isclose(vehicle.nominal_voltage_v, voltage)
            or not math.isclose(vehicle.total_max_thrust_n, 4 * points[-1][0])
            or not math.isclose(vehicle.propulsion_max_power_w, 4 * points[-1][1])):
        raise ValueError("resolved vehicle contradicts its bench profile")
    values = list(rotor_thrusts)
    if len(values) != 4 or not all(math.isfinite(float(t)) for t in values):
        raise ValueError("four finite rotor thrusts required")
    total = vehicle.avionics_power_w
    for thrust in values:
        thrust = min(max(float(thrust), 0.), points[-1][0])
        for (t0, p0), (t1, p1) in zip(points, points[1:]):
            if thrust <= t1:
                total += p0 + (p1 - p0) * (thrust - t0) / (t1 - t0)
                break
    return total
