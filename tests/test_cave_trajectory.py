import numpy as np
import pytest

from task2drone.cave_trajectory import SmoothWaypointReference, certified_free


def test_straight_route_removes_redundant_stops_and_obeys_limits():
    points=np.array([[1.,1.,1.],[1.35,1.,1.],[1.7,1.,1.],[2.05,1.,1.]])
    ref=SmoothWaypointReference(points)
    assert len(ref.waypoints)==2
    assert ref.end_time_s<4.
    assert np.linalg.norm(ref(ref.end_time_s/2)[1])>.3
    assert ref.speed_bound_m_s<=.9+1e-10 and ref.acceleration_bound_m_s2<=1.2+1e-10
    for t in (0.,ref.end_time_s):
        np.testing.assert_allclose(ref(t)[1:],0.,atol=1e-10)


def test_corner_has_shared_nonzero_velocity_and_continuous_acceleration():
    points=np.array([[1.,1.,1.],[2.,1.,1.],[2.,2.,1.]])
    ref=SmoothWaypointReference(points,simplification_tolerance=.01)
    knot=ref.times_s[1]
    assert np.linalg.norm(ref(knot)[1])>.02
    for order in (0,1,2):
        np.testing.assert_allclose(ref(knot-1e-7)[order],ref(knot+1e-7)[order],atol=2e-6)
    t=ref.end_time_s*.23;h=1e-5
    np.testing.assert_allclose((ref(t+h)[0]-ref(t-h)[0])/(2*h),ref(t)[1],atol=1e-7)
    np.testing.assert_allclose((ref(t+h)[1]-ref(t-h)[1])/(2*h),ref(t)[2],atol=1e-7)


def test_inspection_stops_and_out_and_back_survive_simplification():
    points=np.array([[1.,1.,1.],[2.,1.,1.],[3.,1.,1.],[2.,1.,1.],[1.,1.,1.]])
    ref=SmoothWaypointReference(points,stop_indices=(2,))
    assert any(np.array_equal(p,points[2]) for p in ref.waypoints)
    idx=ref.kept_indices.index(2)
    np.testing.assert_allclose(ref(ref.times_s[idx])[0],points[2])
    np.testing.assert_allclose(ref(ref.times_s[idx])[1:],0.,atol=1e-10)
    assert ref.path_length_m>=4.-1e-9


def test_clearance_checks_the_continuous_curve_and_unknown_space():
    cells=np.zeros((110,5,5),dtype=np.int8)
    control=np.linspace([.025,.025,.025],[1.025,.025,.025],6)
    assert certified_free(control,cells,.01,.001)
    cells[50,:,:]=1
    assert not certified_free(control,cells,.01,.001)
    cells[50,:,:]=-1
    assert not certified_free(control,cells,.01,.001)


def test_corner_shortcut_is_rejected_when_its_corridor_is_unknown():
    cells=np.ones((12,12,7),dtype=np.int8)
    cells[2:8,3,3]=0;cells[7,3:9,3]=0
    points=(np.array([[2,3,3],[7,3,3],[7,8,3]])+.5)*.35
    ref=SmoothWaypointReference(points,cells=cells,resolution=.35,radius=.12,simplification_tolerance=2.)
    assert len(ref.waypoints)==3
    for control,verified in zip(ref.controls,ref.clearance_verified):
        if verified: assert certified_free(control,cells,.35,.12)
        else:
            line=control[-1]-control[0]
            assert np.max(np.linalg.norm(np.cross(control-control[0],line),axis=1))<1e-9


def test_duplicate_and_invalid_waypoints_are_handled():
    ref=SmoothWaypointReference(np.ones((3,3)))
    assert np.isfinite(ref.end_time_s) and ref.end_time_s>0
    np.testing.assert_allclose(ref(.1)[0],np.ones(3))
    np.testing.assert_allclose(ref(.1)[1:],0.)
    with pytest.raises(ValueError):SmoothWaypointReference(np.array([[0.,0.,0.],[1.,np.nan,0.]]))
    with pytest.raises(ValueError):SmoothWaypointReference(np.ones((2,3)),max_speed=0.)


def test_duplicate_turnarounds_cannot_erase_a_collinear_excursion():
    points=np.array([[x,1.,1.] for x in (1.,6.,6.,2.,2.,8.)])
    ref=SmoothWaypointReference(points,cells=np.zeros((30,10,10),dtype=np.int8),radius=.05)
    assert ref.path_length_m>=15.-1e-8
    for x in (6.,2.):
        indices=[i for i,p in enumerate(ref.waypoints) if p[0]==x]
        assert indices and any(i in ref.stop_indices for i in indices)


@pytest.mark.parametrize("voxel",((2,1,3),(2,2,3)))
def test_clearance_rejects_exact_lower_and_upper_face_tangency(voxel):
    cells=np.zeros((6,6,6),dtype=np.int8);cells[voxel]=1
    # y=2.125,r=.125 touches the lower voxel; y=1.875 touches the upper.
    y=2.125 if voxel[1]==1 else 1.875
    control=np.linspace([2.25,y,3.25],[2.75,y,3.25],6)
    assert not certified_free(control,cells,1.,.125)


def test_clearance_fallback_stabilizes_across_a_long_chain():
    from task2drone.cave_trajectory import _evaluate
    points=np.array([[.5+i,.5+(.7 if i%2 else 0),.002] for i in range(18)])
    kwargs=dict(keep_indices=tuple(range(18)),simplification_tolerance=0.)
    initial=SmoothWaypointReference(points,**kwargs)
    cells=np.ones((4600,400,1),dtype=np.int8);resolution=.004
    for control in initial.controls:
        samples=np.array([_evaluate(control,u) for u in np.linspace(0.,1.,5001)])
        indices=np.floor(samples/resolution).astype(int)
        for dx in (-1,0,1):
            for dy in (-1,0,1):cells[indices[:,0]+dx,indices[:,1]+dy,0]=0
    cells[int(.75/resolution),:,:]=1
    ref=SmoothWaypointReference(points,cells=cells,resolution=resolution,radius=0.,**kwargs)
    for control,verified in zip(ref.controls,ref.clearance_verified):
        if not verified:
            line=control[-1]-control[0]
            assert np.max(np.linalg.norm(np.cross(control-control[0],line),axis=1))<1e-10
