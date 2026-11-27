"""Versioned course geometry shared by reference, physics, scoring and replay."""

from dataclasses import dataclass, replace
import math

from .models import JsonModel


@dataclass(frozen=True)
class TrackProfile(JsonModel):
    environment_id: str
    ax: float
    ay: float
    gate_inner_m: float = 1.5
    bottleneck_inner_m: float = 1.5
    h: float = 2.5
    dz: float = .8

    def __post_init__(self):
        super().__post_init__()
        if any(getattr(self, key) <= 0 for key in ("ax", "ay", "h", "gate_inner_m", "bottleneck_inner_m")):
            raise ValueError("path dimensions and gate openings must be positive")
        if self.dz < 0 or self.dz >= self.h:
            raise ValueError("altitude variation must be nonnegative and below path height")

    @property
    def minimum_opening_m(self) -> float:
        return min(self.gate_inner_m, self.bottleneck_inner_m)

    def build(self):
        from sim.codesign_sim.track import Figure8
        path = Figure8(self.ax, self.ay, self.h, self.dz)
        track = path.track(6)
        # Gate 2 provides one controllable bottleneck; all other gates are wide.
        track.gates[:] = [replace(gate, inner=self.bottleneck_inner_m if i == 2 else self.gate_inner_m)
                          for i, gate in enumerate(track.gates)]
        return path, track


PROFILES = {
    "alan_figure8_v1": TrackProfile("alan_figure8_v1", 9., 4.5),
    "open_figure8_v1": TrackProfile("open_figure8_v1", 14., 7., 2.4, 2.4),
    "technical_figure8_v1": TrackProfile("technical_figure8_v1", 6., 3.),
    "restricted_figure8_v1": TrackProfile("restricted_figure8_v1", 6., 3., 1.5, .43),
}


def gap_environment_id(width_m: float) -> str:
    """Canonical versioned geometry; reproducible without registering globals."""
    if type(width_m) not in (int, float) or not math.isfinite(width_m) or width_m <= 0:
        raise ValueError("gap width must be finite and positive")
    return "technical_gap_v1:" + repr(float(width_m))


def track_profile(environment_id: str) -> TrackProfile:
    if environment_id.startswith("technical_gap_v1:"):
        try:
            width = float(environment_id.split(":", 1)[1])
            if gap_environment_id(width) != environment_id:
                raise ValueError("noncanonical width")
            return TrackProfile(environment_id, 6., 3., 1.5, width)
        except ValueError as exc:
            raise ValueError(f"invalid gap environment: {environment_id!r}") from exc
    try:
        return PROFILES[environment_id]
    except KeyError:
        raise ValueError(f"unknown environment: {environment_id!r}") from None
