"""Procedural voxel truth used only by acquisition, physics and scoring."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
import math
import numpy as np


@dataclass(frozen=True)
class CaveSpec:
    layout: str = "branch"
    seed: int = 0
    illumination_lux: float = .01
    gap_width_m: float = 1.05
    reflectivity: float = .15
    task: str = "navigate"
    resolution_m: float = .35
    max_time_s: float = 160.
    odometry_noise_m: float = .001

    def __post_init__(self):
        if self.layout not in ("branch", "vault", "maze") or self.task not in ("navigate", "rescue"):
            raise ValueError("unknown cave layout/task")
        if type(self.seed) is not int or not 0 <= self.seed < 2**53:
            raise ValueError("seed must be an integer in [0,2**53)")
        values = (self.illumination_lux, self.gap_width_m, self.reflectivity,
                  self.resolution_m, self.max_time_s, self.odometry_noise_m)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("cave values must be finite")
        if self.illumination_lux < 0 or not .05 <= self.reflectivity <= 1 or not .7 <= self.gap_width_m <= 2.1:
            raise ValueError("invalid lighting, reflectivity or opening")
        if self.resolution_m != .35 or self.max_time_s <= 0 or not 0 <= self.odometry_noise_m <= .03:
            raise ValueError("unsupported voxel resolution, time or odometry noise")
        if not math.isclose(round(self.gap_width_m/self.resolution_m)*self.resolution_m,self.gap_width_m,abs_tol=1e-10):
            raise ValueError("gap width must be an integer number of 0.35 m voxels")

    @property
    def identity(self):
        return "cave-v2:" + hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:24]


class CaveWorld:
    def __init__(self, spec, solid, start, goal, target):
        self.spec, self.solid = spec, solid
        self.resolution = spec.resolution_m
        self.shape = solid.shape
        self.start, self.goal, self.target = map(lambda x: np.asarray(x, float), (start, goal, target))

    @classmethod
    def generate(cls, spec: CaveSpec):
        r = spec.resolution_m
        shape = (42, 24, 14)
        solid = np.ones(shape, bool)
        xyz = (np.indices(shape).transpose(1, 2, 3, 0) + .5) * r
        def carve(lo, hi):
            solid[np.all((xyz >= lo) & (xyz < hi), axis=-1)] = False
        carve((.7, 2.1, .7), (3.5, 5.95, 3.85))
        carve((2.8, 2.8, .7), (5.95, 5.25, 3.85))
        carve((6.65, 2.45, .7), (10.15, 6.65, 3.85))
        carve((9.45, 3.15, .7), (13.65, 6.65, 3.85))
        zlo, zhi = (2.1, 3.85) if spec.layout == "vault" else (.7, 3.15)
        width_cells=round(spec.gap_width_m/r)
        # Odd widths share the center voxel; even widths align to its lower
        # neighbor. Integer slicing preserves the requested physical width.
        first_y=11-width_cells//2
        xs=np.flatnonzero(((np.arange(shape[0])+.5)*r>=5.6)&((np.arange(shape[0])+.5)*r<7.))
        zs=np.flatnonzero(((np.arange(shape[2])+.5)*r>=zlo)&((np.arange(shape[2])+.5)*r<zhi))
        solid[np.ix_(xs,np.arange(first_y,first_y+width_cells),zs)]=False
        # Blind side alcoves make the target-search task require exploration.
        carve((3.5, 1.05, .7), (5.25, 3.5, 3.15))
        carve((7.35, 1.05, .7), (9.1, 3.15, 3.15))
        if spec.layout == "maze":
            solid[25:27, 9:15, 2:11] = True
        rng = np.random.default_rng(spec.seed)
        # Seeded rock pillars, confined to the broad final chamber.
        for _ in range(2):
            ix, iy = int(rng.integers(30, 36)), int(rng.integers(10, 17))
            solid[ix, iy, 2:7] = True
        start = (1.575, 4.025, 1.575)
        goal = (12.775, 4.025, 1.575)
        target = (12.075, 5.775, 2.275)
        w = cls(spec, solid, start, goal, target)
        for station in (start, goal, target):
            index = w.index(station)
            solid[tuple(slice(i-1, i+2) for i in index)] = False
        return w

    def index(self, position):
        return tuple(np.floor(np.asarray(position) / self.resolution).astype(int))

    def center(self, index):
        return (np.asarray(index, float) + .5) * self.resolution

    def collides(self, position, radius_m):
        p = np.asarray(position)
        lo = np.floor((p - radius_m) / self.resolution).astype(int)
        hi = np.floor((p + radius_m) / self.resolution).astype(int)
        if np.any(lo < 0) or np.any(hi >= self.shape):
            return True
        # Sphere-versus-voxel AABB; body envelope uses conservative prop radius.
        indices = np.argwhere(self.solid[tuple(slice(a, b+1) for a,b in zip(lo,hi))]) + lo
        if not len(indices):
            return False
        near = np.maximum(indices*self.resolution-p, 0) + np.minimum((indices+1)*self.resolution-p, 0)
        return bool(np.any(np.sum(near**2, axis=1) <= radius_m**2))

    def line_of_sight(self, origin, destination):
        delta = np.asarray(destination)-origin
        points = np.asarray(origin) + np.linspace(0, 1, max(2, int(np.linalg.norm(delta)/self.resolution*3)))[:,None]*delta
        ijk = np.floor(points/self.resolution).astype(int)
        valid = np.all((ijk>=0)&(ijk<self.shape), axis=1)
        return bool(np.all(valid) and not np.any(self.solid[tuple(ijk.T)]))
