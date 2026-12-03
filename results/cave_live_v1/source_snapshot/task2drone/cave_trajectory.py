"""C2 execution of a recorded route, with measured-map clearance certificates.

This refines an already acquired route. It does not replace online exploration
or use the simulator's truth geometry to plan a shortcut.
"""
from __future__ import annotations

import math
import numpy as np


def _split(control):
    levels=[np.asarray(control,float)]
    while len(levels[-1])>1:
        levels.append((levels[-1][:-1]+levels[-1][1:])/2)
    return np.array([v[0] for v in levels]),np.array([v[-1] for v in levels[::-1]])


def _evaluate(control,u):
    n=len(control)-1
    weights=np.array([math.comb(n,k)*u**k*(1-u)**(n-k) for k in range(n+1)])
    return weights@control


def _norm_bound(control,depth=4):
    if depth==0:return float(np.max(np.linalg.norm(control,axis=1)))
    left,right=_split(control)
    return max(_norm_bound(left,depth-1),_norm_bound(right,depth-1))


def certified_free(control,cells,resolution,radius,*,max_depth=12):
    """Certify the swept sphere using recursive Bezier convex-hull bounds.

    Unknown voxels and the exterior are blocked. A failed certificate does not
    prove collision; it means that this new deviation cannot be justified.
    No sampled-point test is used to assert clearance.
    """
    control=np.asarray(control,float);cells=np.asarray(cells)
    if (control.ndim!=2 or control.shape[1]!=3 or len(control)<2 or not np.isfinite(control).all()
        or cells.ndim!=3 or not math.isfinite(resolution) or resolution<=0
        or not math.isfinite(radius) or radius<0):
        raise ValueError("Invalid control points, occupancy or clearance units")
    # Closed swept bounds include the voxel on either side of an exact plane.
    lo=np.floor(np.nextafter((control.min(axis=0)-radius)/resolution,-np.inf)).astype(int)
    hi=np.floor(np.nextafter((control.max(axis=0)+radius)/resolution,np.inf)).astype(int)
    if np.any(lo<0) or np.any(hi>=cells.shape):return False
    indices=np.argwhere(cells[tuple(slice(a,b+1) for a,b in zip(lo,hi))]!=0)+lo
    if not len(indices):return True
    lower=indices*resolution;upper=lower+resolution
    def visit(points,a,b,depth):
        low,high=points.min(axis=0),points.max(axis=0)
        delta=np.maximum(np.maximum(a-high,low-b),0.)
        relevant=np.sum(delta*delta,axis=1)<=radius*radius+1e-15
        if not np.any(relevant):return True
        if depth==0:return False
        left,right=_split(points)
        return visit(left,a[relevant],b[relevant],depth-1) and visit(right,a[relevant],b[relevant],depth-1)
    return visit(control,lower,upper,max_depth)


def _distance_to_segment(points,a,b):
    d=b-a;norm=float(d@d)
    if norm<1e-20:return np.linalg.norm(points-a,axis=1)
    u=np.clip((points-a)@d/norm,0.,1.)
    return np.linalg.norm(points-a-u[:,None]*d,axis=1)


def _simplify(points,anchors,tolerance,check):
    def section(first,last):
        if last-first<=1:return [first,last]
        distances=_distance_to_segment(points[first:last+1],points[first],points[last])
        worst=int(np.argmax(distances))+first
        error=float(np.max(distances))
        section_points=points[first:last+1];chord=points[last]-points[first];norm=float(chord@chord)
        if norm>0:
            progress=(section_points-points[first])@chord/norm
            ordered=bool(np.all(np.diff(progress)>=0.))
            same_geometry=bool(ordered and np.all(np.cross(section_points-points[first],chord)==0.))
        else:
            ordered=same_geometry=bool(np.all(section_points==points[first]))
        if error<=tolerance and ordered and (same_geometry or check(np.array([points[first],points[last]]))):
            return [first,last]
        if worst in (first,last):worst=(first+last)//2
        return section(first,worst)[:-1]+section(worst,last)
    kept=[]
    for a,b in zip(anchors[:-1],anchors[1:]):kept.extend(section(a,b)[:-1])
    return tuple(kept+[anchors[-1]])


class SmoothWaypointReference:
    """Shared waypoint velocities, zero knot accelerations, certified limits.

    Bounds use subdivided derivative control hulls, so the limits hold between
    samples. One common time scale preserves C2 joins. With a measured map,
    uncertain new curves fall back to the original straight geometry.
    """

    def __init__(self,waypoints,*,cells=None,resolution=.35,radius=.2,
                 stop_indices=(),keep_indices=(),max_speed=.9,max_acceleration=1.2,
                 simplification_tolerance=.35):
        points=np.asarray(waypoints,float)
        if points.ndim!=2 or points.shape[1]!=3 or len(points)<2 or not np.isfinite(points).all():
            raise ValueError("Reference requires at least two finite XYZ points")
        if any(not math.isfinite(v) or v<=0 for v in (max_speed,max_acceleration,resolution)):
            raise ValueError("Speed, acceleration and resolution must be positive")
        if not math.isfinite(radius) or radius<0 or not math.isfinite(simplification_tolerance) or simplification_tolerance<0:
            raise ValueError("Clearance and simplification tolerance must be nonnegative")
        if cells is not None and (np.asarray(cells).ndim!=3 or not np.isin(cells,(-1,0,1)).all()):
            raise ValueError("Occupancy must contain unknown/free/occupied voxels")
        stops={0,len(points)-1,*stop_indices}
        keep={0,len(points)-1,*keep_indices}
        if any(type(i) is not int or not 0<=i<len(points) for i in stops|keep):
            raise ValueError("Waypoint anchor index outside the route")
        delta=np.diff(points,axis=0);length=np.linalg.norm(delta,axis=1)
        for i in range(1,len(points)-1):
            previous,following=i-1,i+1
            while previous>=0 and np.linalg.norm(points[i]-points[previous])<=.015:previous-=1
            while following<len(points) and np.linalg.norm(points[following]-points[i])<=.015:following+=1
            if previous<0 or following==len(points):continue
            before,after=points[i]-points[previous],points[following]-points[i]
            if before@after<math.cos(math.radians(140))*np.linalg.norm(before)*np.linalg.norm(after):
                stops.add(i)
        check=(lambda p:True) if cells is None else (lambda p:certified_free(p,cells,resolution,radius))
        self.kept_indices=_simplify(points,sorted(stops|keep),simplification_tolerance,check)
        self.waypoints=points[list(self.kept_indices)].copy()
        self.stop_indices=tuple(i for i,original in enumerate(self.kept_indices) if original in stops)
        delta=np.diff(self.waypoints,axis=0);length=np.linalg.norm(delta,axis=1)
        durations=np.maximum.reduce((np.full(len(length),.25),1.875*length/max_speed,
                                     np.sqrt((10/math.sqrt(3))*length/max_acceleration)))
        velocity=np.zeros_like(self.waypoints)
        for i in range(1,len(self.waypoints)-1):
            if i in self.stop_indices or min(length[i-1],length[i])<1e-10:continue
            direction=delta[i-1]/length[i-1]+delta[i]/length[i]
            if np.linalg.norm(direction)<1e-10:continue
            speed=min(.6*max_speed,.5*length[i-1]/durations[i-1],.5*length[i]/durations[i])
            velocity[i]=direction/np.linalg.norm(direction)*speed
        def controls():
            result=[]
            for i,t in enumerate(durations):
                a,b=self.waypoints[i:i+2];u=velocity[i]*t/5;v=velocity[i+1]*t/5
                result.append(np.array([a,a+u,a+2*u,b-2*v,b-v,b]))
            return result
        if cells is not None:
            for iteration in range(12):
                changed=False
                for i,control in enumerate(controls()):
                    if check(control):continue
                    for j in (i,i+1):
                        if np.linalg.norm(velocity[j])>0:
                            velocity[j]*=.5
                            if iteration>=10 or np.linalg.norm(velocity[j])<1e-5:velocity[j]=0.
                            changed=True
                if not changed:break
            # Reducing a shared jet can invalidate an earlier neighbor. Finish
            # to a fixed point, zeroing jets monotonically; at most N removals.
            while True:
                unresolved=[i for i,c in enumerate(controls()) if not check(c)
                            and (np.any(velocity[i]) or np.any(velocity[i+1]))]
                if not unresolved:break
                for i in unresolved:velocity[i:i+2]=0.
        self.controls=controls()
        self.clearance_verified=tuple(check(p) if cells is not None else False for p in self.controls)
        speed_bound=acceleration_bound=0.
        for control,t in zip(self.controls,durations):
            speed_bound=max(speed_bound,_norm_bound(5*np.diff(control,axis=0))/t)
            acceleration_bound=max(acceleration_bound,_norm_bound(20*np.diff(control,n=2,axis=0))/t**2)
        scale=max(1.,speed_bound/max_speed,math.sqrt(acceleration_bound/max_acceleration))*(1+1e-12)
        self.durations=durations*scale
        self.times_s=np.concatenate(([0.],np.cumsum(self.durations)))
        self.end_time_s=float(self.times_s[-1])
        self.speed_bound_m_s=speed_bound/scale
        self.acceleration_bound_m_s2=acceleration_bound/scale**2
        self.zero=np.zeros(3)
        # Quadrature is for reporting length only, never for clearance/limit proofs.
        nodes,weights=np.polynomial.legendre.leggauss(24)
        self.path_length_m=sum(float(sum(w*np.linalg.norm(_evaluate(5*np.diff(c,axis=0),(u+1)/2))
                                        for u,w in zip(nodes,weights)))/2 for c in self.controls)

    def __call__(self,time_s):
        if time_s>=self.end_time_s:return self.waypoints[-1],self.zero,self.zero
        i=max(0,int(np.searchsorted(self.times_s,time_s,side="right"))-1)
        t=self.durations[i];u=np.clip((time_s-self.times_s[i])/t,0.,1.)
        c=self.controls[i]
        return (_evaluate(c,u),_evaluate(5*np.diff(c,axis=0),u)/t,
                _evaluate(20*np.diff(c,n=2,axis=0),u)/t**2)

    def drawing_points(self):
        return np.array([_evaluate(c,u) for c in self.controls for u in np.linspace(0,1,13)])
