"""Regression tests for the cave hardware choices and their provenance."""

from dataclasses import replace
import hashlib
import json

import pytest

from task2drone.sensors import catalog_hash, catalog_payload, compute_catalog, sensor_bundles, sensor_catalog


def test_range_sources_and_thermal_observation_have_distinct_geometry():
    sensors = sensor_catalog()
    c1, mid360, depth, thermal = (sensors[key] for key in ("c1", "mid360", "d455", "lepton35"))
    assert c1.fov_horizontal_deg == 360
    assert c1.fov_vertical_deg == 0
    assert c1.range_m == 6
    assert mid360.fov_vertical_deg == 59
    assert mid360.vertical_center_deg == 22.5
    assert mid360.raw_samples_per_second == 200_000
    assert depth.active_ir and depth.metric_depth
    assert (depth.min_range_m, depth.range_m) == (0.6, 6.0)
    assert not thermal.active_ir and not thermal.metric_depth
    assert thermal.range_noise_m is None


def test_bundles_charge_sensor_and_installation_costs():
    catalog = sensor_catalog()
    bundles = sensor_bundles()
    assert set(bundles) == {"lidar_2d", "lidar_2d_thermal", "lidar_3d", "lidar_3d_thermal",
                            "depth", "depth_thermal"}
    for bundle in bundles.values():
        parts = [catalog[key] for key in bundle.sensor_ids]
        assert sum(part.metric_depth for part in parts) == 1
        for attribute in ("mass_kg", "power_w", "cost_usd"):
            assert getattr(bundle, attribute) > sum(getattr(part, attribute) for part in parts)
    assert bundles["depth_thermal"].mass_kg > bundles["depth"].mass_kg
    assert bundles["lidar_2d_thermal"].power_w > bundles["lidar_2d"].power_w
    assert bundles["lidar_3d_thermal"].cost_usd > bundles["lidar_3d"].cost_usd


def test_compute_has_a_resource_cost_for_lower_latency():
    compute = compute_catalog()
    light, fast = compute["lightweight"], compute["fast"]
    assert fast.base_latency_s < light.base_latency_s
    for attribute in ("points_per_second", "power_w", "mass_kg", "cost_usd"):
        assert getattr(fast, attribute) > getattr(light, attribute)


def test_invalid_specifications_are_rejected():
    sensor = sensor_catalog()["mid360"]
    with pytest.raises(ValueError, match="range"):
        replace(sensor, range_m=sensor.min_range_m)
    with pytest.raises(ValueError, match="distribution|metric depth"):
        replace(sensor, metric_depth=False)
    with pytest.raises(ValueError, match="mass_kg"):
        replace(sensor, mass_kg=float("nan"))
    with pytest.raises(ValueError, match="points_per_second"):
        replace(compute_catalog()["fast"], points_per_second=0)


def test_catalog_hash_covers_serializable_parts_and_assumptions():
    payload = catalog_payload()
    assert json.loads(json.dumps(payload)) == payload
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert catalog_hash() == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert payload["sensors"]["d455"]["source_url"].startswith("https://www.realsenseai.com/")
    assert "estimate" in payload["assumptions"]["pricing"]
    payload["sensors"]["d455"]["range_m"] = 100.0
    assert catalog_payload()["sensors"]["d455"]["range_m"] == 6.0
