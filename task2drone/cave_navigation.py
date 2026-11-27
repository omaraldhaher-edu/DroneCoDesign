"""Reachable exploration and image coverage derived solely from onboard observations."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

from .cave_perception import inflated_obstacles


def _neighbors(array, planar=False):
    for axis in range(2 if planar else 3):
        for offset in (-1, 1):
            yield np.roll(array, offset, axis=axis)


class ReachableMap:
    """Shortest cardinal distances through observed free space after body inflation."""

    def __init__(self, measured, start, radius, *, planar):
        self.start = tuple(start)
        self.planar = planar
        self.blocked = inflated_obstacles(measured, radius)
        free = (measured.cells == 0) & ~self.blocked
        for axis in range(3):
            free.swapaxes(0, axis)[[0, -1], ...] = False
        if planar:
            free[:, :, :start[2]] = False
            free[:, :, start[2]+1:] = False
        free[start] = True
        self.clearance = sum(n.astype(np.int8) for n in _neighbors(free, planar))
        self.distance = np.full(free.shape, -1, dtype=np.int16)
        self.distance[start] = 0
        # Work on one slice for planar hardware. Padding prevents wrapped edges.
        steps = self.distance[:, :, start[2]] if planar else self.distance
        open_cells = free[:, :, start[2]] if planar else free
        wave = steps == 0
        depth = 0
        while np.any(wave):
            wave = np.logical_or.reduce(list(_neighbors(wave, planar))) & open_cells & (steps == -1)
            depth += 1
            steps[wave] = depth

    def path(self, goal):
        if goal is None or self.distance[goal] < 0:
            return []
        here = tuple(goal)
        path = [here]
        while here != self.start:
            options = []
            for axis in range(2 if self.planar else 3):
                for move in (-1, 1):
                    node = list(here)
                    node[axis] += move
                    node = tuple(node)
                    if self.distance[node] == self.distance[here] - 1:
                        # Prefer well-observed adjoining cells and straight segments on ties.
                        straight = len(path) == 1 or path[-2][axis] != here[axis]
                        options.append((int(self.clearance[node]), straight, node))
            here = max(options)[-1]
            path.append(here)
        return path[::-1]


@lru_cache(maxsize=96)
def _camera_rays(yaw, panoramic):
    angles = (np.arange(96) * (2 * np.pi / 96) if panoramic else
              np.linspace(-math.radians(28.5), math.radians(28.5), 21)) + yaw
    az, el = np.meshgrid(angles, np.radians([-21., -14., -7., 0., 7., 14., 21.]))
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=-1).reshape(-1, 3)


def _local_counts(values, half_width):
    """Square-window sums for grouping nearby frontier or imager evidence on a slice."""
    pad = np.pad(values.astype(np.int32), half_width)
    integral = np.pad(pad, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    w = 2 * half_width + 1
    return integral[w:, w:] - integral[:-w, w:] - integral[w:, :-w] + integral[:-w, :-w]


class SearchCoverage:
    def __init__(self, measured):
        self.seen = np.zeros(measured.cells.shape, dtype=bool)
        self.vantages = []
        self.goal = None
        self.goal_yaw = None

    def observe(self, measured, position, yaw, *, panoramic, range_m):
        """Project acquired imager frames only through measured, unoccluded free voxels."""
        rays = _camera_rays(round(yaw, 5), panoramic)
        samples = np.arange(0., range_m, measured.resolution / 2)
        xyz = position + rays[:, None, :] * samples[None, :, None]
        indices = np.floor(xyz / measured.resolution).astype(int)
        inside = np.all((indices >= 0) & (indices < measured.cells.shape), axis=2)
        indices = np.clip(indices, 0, np.asarray(measured.cells.shape)-1)
        free = inside & (measured.cells[tuple(indices.transpose(2, 0, 1))] == 0)
        seen = indices[np.logical_and.accumulate(free, axis=1)]
        if len(seen):
            self.seen[tuple(seen.T)] = True

    def choose_vantage(self, measured, reachable, imager_active):
        """Rank accessible observation stations by local frontier and uninspected area.

        Connected local frontier patches contribute proportionally to their size.
        The current flight plane is preferred for a level imager. Nonplanar sensors
        can reach other height slices when an elevation change is needed.
        """
        start = reachable.start
        if self.goal is not None and self.goal != start and reachable.distance[self.goal] > 0:
            return self.goal
        if self.goal is not None:
            self.vantages.append(self.goal)
        self.goal = None
        self.goal_yaw = None
        free = measured.cells == 0
        frontier = free & np.logical_or.reduce(list(_neighbors(measured.cells == -1, planar=True)))
        best = None
        levels = [start[2]] if reachable.planar else range(1, free.shape[2]-1)
        xx, yy = np.indices(free.shape[:2])
        for z in levels:
            travel = reachable.distance[:, :, z]
            candidates = travel >= 2
            for station in self.vantages:
                candidates &= (xx-station[0])**2+(yy-station[1])**2+(z-station[2])**2 > 8
            if not np.any(candidates):
                continue
            # Cluster support rewards substantial frontier patches and discounts isolated holes.
            edge = frontier[:, :, z]
            supported = edge & (_local_counts(edge, 1) >= 2)
            fresh = (free[:, :, z] & ~self.seen[:, :, z]) if imager_active else np.zeros_like(edge)
            information = _local_counts(supported, 3) + .75 * _local_counts(fresh, 4)
            merit = information / (1. + .045 * travel.clip(min=0) + .5*abs(z-start[2]))
            # Central stations see a larger angular sector and tolerate localization error.
            merit *= .55 + .10 * reachable.clearance[:, :, z]
            candidates &= information > 0
            if not np.any(candidates):
                continue
            flat = np.argmax(np.where(candidates, merit, -np.inf))
            x, y = np.unravel_index(flat, merit.shape)
            candidate = (float(merit[x, y]), (int(x), int(y), int(z)))
            if best is None or candidate > best:
                best = candidate
        if best is not None:
            self.goal = best[1]
            x, y, z = self.goal
            # Aim at the densest uninspected/frontier sector from the selected station.
            interest = (frontier[:, :, z].astype(float) +
                        (free[:, :, z] & ~self.seen[:, :, z]) * float(imager_active))
            dx, dy = xx-x, yy-y
            nearby = (dx*dx+dy*dy <= 64) & ((dx != 0) | (dy != 0))
            sector = (np.rint(np.arctan2(dy, dx)/(np.pi/4)).astype(int) % 8)[nearby]
            totals = np.bincount(sector, weights=interest[nearby], minlength=8)
            self.goal_yaw = int(np.argmax(totals)) * np.pi/4
        return self.goal


def approach_bearing(measured, reachable, pose, origin, bearing, estimate):
    """Choose a reachable observation station that advances along a measured sight line."""
    nodes = np.argwhere(reachable.distance > 0)
    if not len(nodes):
        return []
    points = (nodes + .5) * measured.resolution
    travel = reachable.distance[tuple(nodes.T)] * measured.resolution
    if estimate is not None:
        remaining = np.linalg.norm(points-estimate, axis=1)
        progress = np.linalg.norm(pose-estimate)-remaining
        score = progress - .19*travel
    else:
        vectors = points-origin
        advance = vectors @ bearing
        cross = np.linalg.norm(vectors-advance[:, None]*bearing, axis=1)
        progress = advance - np.dot(pose-origin, bearing)
        score = progress - 1.5*cross - .22*travel
    valid = (progress > .12) & (travel < 4.) & (np.linalg.norm(points-pose, axis=1) < 2.7)
    if not np.any(valid):
        return []
    selected = tuple(nodes[np.argmax(np.where(valid, score, -np.inf))])
    return reachable.path(selected)


def straight_waypoint(path, measured, max_cells=3):
    """Combine only collinear cardinal moves through measured free centers."""
    if len(path) < 2 or measured.cells[path[1]] != 0:
        return None
    end = 1
    axis = np.subtract(path[1], path[0])
    while end < min(len(path)-1, max_cells):
        if measured.cells[path[end+1]] != 0 or not np.array_equal(np.subtract(path[end+1], path[end]), axis):
            break
        end += 1
    return path[end]


def refined_return(measured, pose, radius, breadcrumbs):
    """Resolve a blocked center-grid return on a half-voxel horizontal lattice.

    Both nodes and edge midpoints must clear all measured occupied AABBs.
    Only stations already flown at this altitude can be recovery goals.
    """
    cells = measured.cells
    r = measured.resolution
    start = measured.index(pose)
    plane = start[2]
    stations = [station for station in breadcrumbs if station[2] == plane and station != start]
    if not stations:
        return []
    # A quarter-voxel mask simultaneously tests the half-grid nodes and edge midpoints.
    # For axis-aligned segments, distance to an AABB is minimal at an endpoint or
    # where the segment lies alongside its face (also sampled by this lattice).
    ix, iy = np.indices((4*cells.shape[0], 4*cells.shape[1]))
    x, y = ix/4, iy/4
    cx, cy = ix//4, iy//4
    z = pose[2]/r
    free = cells[cx, cy, plane] == 0
    envelope = radius/r
    margin = math.ceil(envelope)
    for dx in range(-margin, margin+1):
        for dy in range(-margin, margin+1):
            ox, oy = cx+dx, cy+dy
            dist_x = np.maximum(np.maximum(ox-x, x-ox-1), 0)
            dist_y = np.maximum(np.maximum(oy-y, y-oy-1), 0)
            planar2 = dist_x*dist_x+dist_y*dist_y
            ox = np.clip(ox, 0, cells.shape[0]-1)
            oy = np.clip(oy, 0, cells.shape[1]-1)
            for oz in range(max(0, plane-margin), min(cells.shape[2], plane+margin+1)):
                dz = max(oz-z, z-oz-1, 0.)
                free &= ~((planar2+dz*dz <= envelope*envelope) & (cells[ox, oy, oz] == 1))
    nodes = free[::2, ::2]
    origin = tuple(np.rint(pose[:2]/r*2).astype(int))
    if not nodes[origin]:
        return []
    # The estimated pose may be off-lattice after an image-controlled microstep.
    # Use the conservative quarter-grid support around its connector to the lattice.
    actual = pose[:2]/r*4
    snapped = np.asarray(origin)*2
    lo = np.floor(np.minimum(actual, snapped)+1e-8).astype(int)
    hi = np.ceil(np.maximum(actual, snapped)-1e-8).astype(int)
    if not np.all(free[lo[0]:hi[0]+1,lo[1]:hi[1]+1]):
        return []
    from collections import deque
    pred = {origin: None}
    queue = deque([origin])
    goals = [(2*int(q[0])+1, 2*int(q[1])+1) for q in stations]
    while queue:
        node = queue.popleft()
        if node == goals[0]:
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            other = (node[0]+dx, node[1]+dy)
            if (0 < other[0] < nodes.shape[0]-1 and 0 < other[1] < nodes.shape[1]-1 and
                    other not in pred and nodes[other] and free[2*node[0]+dx, 2*node[1]+dy]):
                pred[other] = node
                queue.append(other)
    node = next((q for q in goals if q in pred and q != origin), None)
    route = []
    while node is not None:
        route.append(np.array([node[0]*r/2, node[1]*r/2, pose[2]]))
        node = pred[node]
    return route[::-1]
