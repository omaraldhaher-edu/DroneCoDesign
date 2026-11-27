"""Range acquisition, measured occupancy and planning with no truth-map input."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import heapq
import itertools
import math
import numpy as np


@dataclass
class RangeScan:
    directions: np.ndarray
    ranges_m: np.ndarray
    hit: np.ndarray
    valid: np.ndarray


class MeasuredMap:
    def __init__(self, shape, resolution):
        self.cells = np.full(shape, -1, dtype=np.int8)  # unknown/free/occupied
        self.evidence = np.zeros(shape, dtype=np.int16)
        self.resolution = resolution

    def index(self, p):
        return tuple(np.floor(np.asarray(p)/self.resolution).astype(int))

    def center(self, i):
        return (np.asarray(i)+.5)*self.resolution


def ray_scan(world, origin, directions, max_range, min_range, noise, rng, *, dropout=0.):
    directions = np.asarray(directions, float)
    if directions.ndim != 2 or directions.shape[1] != 3 or not np.allclose(np.linalg.norm(directions,axis=1),1):
        raise ValueError("scan directions must be unit vectors")
    distances = np.append(np.arange(world.resolution/4, max_range, world.resolution/3), max_range)
    points = np.asarray(origin)[None,None,:] + directions[:,None,:]*distances[None,:,None]
    indices = np.floor(points/world.resolution).astype(int)
    inside = np.all((indices>=0)&(indices<world.shape), axis=-1)
    clipped = np.clip(indices, 0, np.asarray(world.shape)-1)
    blocked = ~inside | world.solid[tuple(clipped.transpose(2,0,1))]
    hit = np.any(blocked,axis=1)
    first = np.argmax(blocked,axis=1)
    ranges = np.where(hit, distances[first], max_range)
    valid = (ranges>=min_range) & (rng.random(len(directions))>=dropout)
    ranges = np.clip(ranges+rng.normal(0,noise,len(directions)), min_range, max_range)
    return RangeScan(directions, ranges, hit, valid)


def integrate_scan(measured, estimated_origin, scan, *, planar_extrusion_m=0.):
    free_indices=[]; hit_indices=[]
    for direction, distance, hit, valid in zip(scan.directions, scan.ranges_m, scan.hit, scan.valid):
        if not valid:
            continue
        samples = np.arange(0, max(0,distance-measured.resolution*.65), measured.resolution/3)
        indices = np.floor((estimated_origin+samples[:,None]*direction)/measured.resolution).astype(int)
        indices = indices[np.all((indices>=0)&(indices<measured.cells.shape),axis=1)]
        if len(indices):
            free_indices.append(indices)
            # Explicit 2D-map extrusion assumption. It cannot certify overhangs.
            if planar_extrusion_m:
                for dz in range(-math.ceil(planar_extrusion_m/measured.resolution), math.ceil(planar_extrusion_m/measured.resolution)+1):
                    j=indices.copy(); j[:,2]+=dz
                    j=j[(j[:,2]>=0)&(j[:,2]<measured.cells.shape[2])]
                    free_indices.append(j)
        if hit:
            endpoint=measured.index(estimated_origin+distance*direction)
            if all(0<=i<n for i,n in zip(endpoint,measured.cells.shape)):
                hit_indices.append(endpoint)
    # Bayesian-style bounded evidence: repeated free observations can correct
    # isolated noisy hits; never clear beyond a hit along its own ray.
    if free_indices:
        i=np.unique(np.concatenate(free_indices),axis=0)
        measured.evidence[tuple(i.T)]-=2
    if hit_indices:
        i=np.unique(np.asarray(hit_indices),axis=0)
        measured.evidence[tuple(i.T)]+=5
    np.clip(measured.evidence,-6,12,out=measured.evidence)
    measured.cells[measured.evidence<0]=0
    measured.cells[measured.evidence>1]=1


@lru_cache(maxsize=64)
def sensor_directions(kind, horizontal_deg, vertical_deg, samples, yaw=0., vertical_center_deg=0.):
    if kind == "lidar_2d":
        az=np.linspace(-math.pi, math.pi, samples, endpoint=False)+yaw
        el=np.zeros(samples)
    else:
        nv=max(5,int(math.sqrt(samples*vertical_deg/max(horizontal_deg,1))))
        nh=max(8,samples//nv)
        a=np.linspace(-horizontal_deg/2,horizontal_deg/2,nh,endpoint=horizontal_deg<359)*math.pi/180+yaw
        e=(np.linspace(-vertical_deg/2,vertical_deg/2,nv)+vertical_center_deg)*math.pi/180
        az,el=np.meshgrid(a,e); az,el=az.ravel(),el.ravel()
    return np.column_stack((np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)))


def inflated_obstacles(measured, radius_m):
    occupied=measured.cells==1
    blocked=occupied.copy()
    n=math.ceil(radius_m/measured.resolution)
    for offset in itertools.product(range(-n,n+1),repeat=3):
        if sum(max(0,abs(i)-.5)**2 for i in offset)*measured.resolution**2 > radius_m**2:
            continue
        src=tuple(slice(max(0,-d), min(s,s-d)) for d,s in zip(offset,occupied.shape))
        dst=tuple(slice(max(0,d), min(s,s+d)) for d,s in zip(offset,occupied.shape))
        blocked[dst] |= occupied[src]
    return blocked


def plan_path(measured, start, goal, *, radius_m=.2, planar=False):
    """Six-connected A* with unknown-space penalty; no access to CaveWorld."""
    shape=measured.cells.shape
    if any(not 0<=i<n for p in (start,goal) for i,n in zip(p,shape)):
        return []
    blocked=inflated_obstacles(measured,radius_m)
    blocked[start]=False
    moves=((1,0,0),(-1,0,0),(0,1,0),(0,-1,0)) if planar else ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
    queue=[(0.,0.,start)]; cost={start:0.}; prev={}
    while queue:
        _,g,p=heapq.heappop(queue)
        if g != cost[p]: continue
        if p==goal:
            path=[p]
            while p in prev: p=prev[p]; path.append(p)
            return path[::-1]
        for move in moves:
            q=tuple(a+b for a,b in zip(p,move))
            if any(i<1 or i>=n-1 for i,n in zip(q,shape)) or blocked[q]: continue
            v=g+(3. if measured.cells[q]==-1 else 1.)
            if v<cost.get(q,float('inf')):
                cost[q]=v; prev[q]=p
                h=sum(abs(a-b) for a,b in zip(q,goal))
                heapq.heappush(queue,(v+h,v,q))
    return []
