"""Manufacturer-anchored cave sensors and estimated onboard compute options."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Literal


SensorKind = Literal["lidar_2d", "lidar_3d", "depth", "thermal"]

_C1 = "https://www.slamtec.com/en/c1/spec"
_C1_DATASHEET = (
    "https://bucket-download.slamtec.com/2d4664be9f9f5c748f3b608f2cf1862962b168eb/"
    "SLAMTEC_rplidar_datasheet_C1_v1.1_en.pdf"
)
_MID360 = "https://www.livoxtech.com/mid-360/specs"
_D455 = "https://www.realsenseai.com/products/450-series/"
_D455_DATASHEET = (
    "https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf"
)
_LEPTON = "https://oem.flir.com/products/lepton/?model=500-0771-01"
_SUPPLY_EFFICIENCY = 0.90


def _validate_positive(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True)
class SensorSpec:
    """Device-level properties and the simulator's subsampled stream settings.

    For a thermal imager the range window limits modeled target observations.
    Its output has no range samples or range noise.
    """

    id: str
    name: str
    kind: SensorKind
    mass_kg: float
    power_w: float
    cost_usd: float
    fov_horizontal_deg: float
    fov_vertical_deg: float
    vertical_center_deg: float
    range_m: float
    min_range_m: float
    rate_hz: float
    range_noise_m: float | None
    points_per_frame: int
    active_ir: bool
    metric_depth: bool
    raw_samples_per_second: float
    source_url: str
    high_reflectivity_range_m: float | None = None

    def __post_init__(self) -> None:
        _validate_positive(
            mass_kg=self.mass_kg, power_w=self.power_w, cost_usd=self.cost_usd,
            rate_hz=self.rate_hz, raw_samples_per_second=self.raw_samples_per_second,
        )
        if self.kind not in ("lidar_2d", "lidar_3d", "depth", "thermal"):
            raise ValueError(f"unknown sensor kind {self.kind!r}")
        if not 0 < self.fov_horizontal_deg <= 360:
            raise ValueError("horizontal field of view must be in (0, 360]")
        vertical_limit = abs(self.vertical_center_deg) + self.fov_vertical_deg / 2
        if not 0 <= self.fov_vertical_deg <= 180 or not 0 <= vertical_limit <= 90:
            raise ValueError("vertical field of view must lie within ±90 degrees")
        if (self.kind == "lidar_2d") != (self.fov_vertical_deg == 0):
            raise ValueError("only a 2D lidar has a planar field of view")
        if not math.isfinite(self.range_m) or not 0 <= self.min_range_m < self.range_m:
            raise ValueError("range must be finite and greater than the nonnegative minimum range")
        if self.high_reflectivity_range_m is not None and (
            not math.isfinite(self.high_reflectivity_range_m)
            or self.high_reflectivity_range_m < self.range_m
        ):
            raise ValueError("high-reflectivity range must be finite and at least as large as range")
        if self.metric_depth != (self.kind != "thermal"):
            raise ValueError("metric depth is only supported by ranging sensors")
        if self.metric_depth != (self.range_noise_m is not None):
            raise ValueError("a range noise distribution requires metric depth")
        if self.range_noise_m is not None:
            _validate_positive(range_noise_m=self.range_noise_m)
        if (
            type(self.points_per_frame) is not int
            or self.points_per_frame <= 0
            or self.points_per_frame * self.rate_hz > self.raw_samples_per_second
        ):
            raise ValueError("points_per_frame must represent a positive subsample of the device stream")
        if not self.id or not self.name or not self.source_url.startswith("https://"):
            raise ValueError("sensor id, name, and HTTPS manufacturer source are required")


@dataclass(frozen=True)
class SensorBundle:
    """Installed sensor totals, including mounts, leads, and supply losses."""

    id: str
    name: str
    sensor_ids: tuple[str, ...]
    mass_kg: float
    power_w: float
    cost_usd: float

    def __post_init__(self) -> None:
        _validate_positive(mass_kg=self.mass_kg, power_w=self.power_w, cost_usd=self.cost_usd)
        if (
            not self.id or not self.name or not self.sensor_ids
            or len(set(self.sensor_ids)) != len(self.sensor_ids)
        ):
            raise ValueError("a named sensor bundle requires distinct sensor IDs")


@dataclass(frozen=True)
class ComputeSpec:
    """Installed generic tier with an assumed reduced-stream service rate."""

    id: str
    name: str
    mass_kg: float
    power_w: float
    cost_usd: float
    base_latency_s: float
    points_per_second: float

    def __post_init__(self) -> None:
        _validate_positive(
            mass_kg=self.mass_kg, power_w=self.power_w, cost_usd=self.cost_usd,
            base_latency_s=self.base_latency_s, points_per_second=self.points_per_second,
        )
        if not self.id or not self.name:
            raise ValueError("compute id and name are required")


_SENSORS = (
    SensorSpec(
        id="c1", name="SLAMTEC RPLIDAR C1", kind="lidar_2d",
        mass_kg=0.110, power_w=1.15, cost_usd=99.0,
        fov_horizontal_deg=360.0, fov_vertical_deg=0.0, vertical_center_deg=0.0,
        range_m=6.0, min_range_m=0.05, rate_hz=10.0, range_noise_m=0.03,
        points_per_frame=96, active_ir=True, metric_depth=True,
        raw_samples_per_second=5_000, source_url=_C1, high_reflectivity_range_m=12.0,
    ),
    SensorSpec(
        id="mid360", name="Livox MID-360", kind="lidar_3d",
        mass_kg=0.265, power_w=6.5, cost_usd=649.0,
        fov_horizontal_deg=360.0, fov_vertical_deg=59.0, vertical_center_deg=22.5,
        range_m=40.0, min_range_m=0.20, rate_hz=10.0, range_noise_m=0.02,
        points_per_frame=288, active_ir=True, metric_depth=True,
        raw_samples_per_second=200_000, source_url=_MID360, high_reflectivity_range_m=70.0,
    ),
    SensorSpec(
        id="d455", name="RealSense D455", kind="depth",
        mass_kg=0.116, power_w=3.5, cost_usd=419.0,
        fov_horizontal_deg=87.0, fov_vertical_deg=58.0, vertical_center_deg=0.0,
        range_m=6.0, min_range_m=0.60, rate_hz=30.0, range_noise_m=0.04,
        points_per_frame=192, active_ir=True, metric_depth=True,
        raw_samples_per_second=1280 * 720 * 30, source_url=_D455,
    ),
    SensorSpec(
        id="lepton35", name="Teledyne FLIR Lepton 3.5", kind="thermal",
        mass_kg=0.0009, power_w=0.15, cost_usd=164.0,
        fov_horizontal_deg=57.0, fov_vertical_deg=44.3, vertical_center_deg=0.0,
        range_m=6.0, min_range_m=0.0, rate_hz=8.6, range_noise_m=None,
        points_per_frame=192, active_ir=False, metric_depth=False,
        raw_samples_per_second=160 * 120 * 8.6, source_url=_LEPTON,
    ),
)

_COMPUTE = (
    ComputeSpec("lightweight", "Lightweight onboard compute", 0.065, 5.0, 85.0, 0.025, 10_000),
    ComputeSpec("fast", "High-throughput onboard compute", 0.145, 14.0, 260.0, 0.010, 40_000),
)

# Bare-device figures exclude the installed items needed to mount, connect and power them.
_INSTALLATION = {
    "c1": {"mass_kg": 0.018, "power_w": 0.0, "cost_usd": 18.0},
    "mid360": {"mass_kg": 0.035, "power_w": 0.0, "cost_usd": 35.0},
    "d455": {"mass_kg": 0.020, "power_w": 0.0, "cost_usd": 18.0},
    "lepton35": {"mass_kg": 0.012, "power_w": 0.20, "cost_usd": 40.0},
}


def sensor_catalog() -> dict[str, SensorSpec]:
    """Return device-level records by ID."""
    return {sensor.id: sensor for sensor in _SENSORS}


def compute_catalog() -> dict[str, ComputeSpec]:
    """Return estimated installed compute tiers by ID."""
    return {compute.id: compute for compute in _COMPUTE}


def sensor_bundles() -> dict[str, SensorBundle]:
    """Return the six perception bundles with additive installation totals."""
    catalog = sensor_catalog()
    bundles = {}
    for ranging_id in ("c1", "mid360", "d455"):
        ranging = catalog[ranging_id]
        for sensor_ids in ((ranging_id,), (ranging_id, "lepton35")):
            parts = [catalog[sensor_id] for sensor_id in sensor_ids]
            installation = [_INSTALLATION[sensor_id] for sensor_id in sensor_ids]
            bundle_id = "_".join(part.kind for part in parts)
            device_power_w = sum(part.power_w for part in parts)
            accessory_power_w = sum(extra["power_w"] for extra in installation)
            bundles[bundle_id] = SensorBundle(
                id=bundle_id, name=" + ".join(part.name for part in parts), sensor_ids=sensor_ids,
                mass_kg=sum(part.mass_kg for part in parts) + sum(extra["mass_kg"] for extra in installation),
                power_w=(device_power_w + accessory_power_w) / _SUPPLY_EFFICIENCY,
                cost_usd=sum(part.cost_usd for part in parts) + sum(extra["cost_usd"] for extra in installation),
            )
    return bundles


def catalog_payload() -> dict:
    """Return the catalog and its modeling assumptions as JSON-native values."""
    return {
        "dataset": "cave-sensors-compute-v1",
        "sources_checked_on": "2026-11-27",
        "sensors": {key: asdict(sensor) for key, sensor in sensor_catalog().items()},
        "bundles": {
            key: {**asdict(bundle), "sensor_ids": list(bundle.sensor_ids)}
            for key, bundle in sensor_bundles().items()
        },
        "compute": {key: asdict(compute) for key, compute in compute_catalog().items()},
        "references": {
            "c1_datasheet": _C1_DATASHEET,
            "c1_mass": "https://www.slamtec.com/en/products",
            "d455_datasheet": _D455_DATASHEET,
            "d455_mass": (
                "https://support.realsenseai.com/hc/en-us/community/posts/"
                "19069743039891-Weight-of-Depth-Cameras"
            ),
        },
        "assumptions": {
            "pricing": "All USD prices are simulation budget estimates; tax and shipping are excluded.",
            "installation": {key: dict(extra) for key, extra in _INSTALLATION.items()},
            "supply_efficiency": _SUPPLY_EFFICIENCY,
            "compute": (
                "Generic installed tiers include cooling and power conversion. Latency and reduced-stream "
                "processing rates are engineering assumptions without onboard hardware benchmarks."
            ),
            "sampling": (
                "points_per_frame counts simulated subsamples; raw_samples_per_second describes device output."
            ),
            "c1": "Ideal planar scan; use the 10%-reflectivity range and a modeled 30 mm noise scale.",
            "mid360": (
                "Use the 10%-reflectivity range and 0.20 m minimum for the precision-rated window. "
                "The 20 mm noise scale is held constant."
            ),
            "d455": (
                "Use active IR stereo at 1280x720/30 Hz and the 0.6–6 m ideal range. "
                "Power uses the 5 V, 700 mA USB supply bound. The 40 mm noise scale is modeled."
            ),
            "lepton35": (
                "Use an assumed 6 m thermal observation cap and a 44.3° vertical field derived from "
                "the nominal horizontal FOV and 4:3 pixel aspect ratio. Observations carry no metric depth."
            ),
        },
    }


def catalog_hash() -> str:
    """Return the SHA-256 of the canonical catalog snapshot."""
    canonical = json.dumps(catalog_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
