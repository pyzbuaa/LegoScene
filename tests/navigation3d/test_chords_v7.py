"""Adversarial continuous coverage tests; no simulation or GPU initialization."""
import os,copy,math
from pathlib import Path
import numpy as np
import pytest
from legoscene.navigation.spatial import training_continuity as t
from legoscene.navigation.spatial import training_labels as labels
def box(start,end,scale=1.0):
    return dict(A=(np.r_[np.eye(3),-np.eye(3)]*scale).tolist(),b=(np.array([end,1,1,-start,1,1])*scale).tolist())
def rows(x,y=0,z=0):
    return [dict(root_xyz_m=[v,y,z]) for v in x]
def test_origin():
    assert labels.VERSION==7 and 6 in labels.ARCHIVED_VERSIONS
    assert Path(t.__file__).resolve().parent==Path(labels.__file__).resolve().parent
@pytest.mark.parametrize('order',[(0,1),(1,0)])
@pytest.mark.parametrize('scale',[.003,1.,1933.])
def test_endpoints_are_not_a_continuity_proof(order,scale):
    c=dict(cells=[box(-1,.4,scale),box(.4009,1.,scale)])
    snap=copy.deepcopy(c)
    result=t.uncovered_chords(c,rows(order))
    assert result[0][0]==0 and abs(result[0][1]-.000898)<1.e-10
    assert snap==c
@pytest.mark.parametrize('offset',[0,-.1,-.35])
def test_sorted_union(offset):
    c=dict(cells=[box(.8+offset,1),box(0,.25),box(.25,.8),box(.3,.55)])
    assert not t.uncovered_chords(c,rows([0,1,.8,0,0,.2]))
def test_multiple_disjoint_gaps():
    c=dict(cells=[box(.65,1),box(0,.24),box(.33,.55)])
    r=t.uncovered_chords(c,rows([0,.1,1,1]))
    assert r[0][0]==1 and abs(r[0][1]-.189996)<1.e-10
def test_boundary_parallel():
    c=dict(cells=[box(-1,.5),box(.5,1)])
    assert not t.uncovered_chords(c,rows([0.,.1,1.],1.,1.))
    with pytest.raises(ValueError,match='Uncovered'):t.uncovered_chords(c,rows([0.,.5],1.001,0.))
def test_thin_vertical_separation():
    low=box(0,1);low['b'][2]=.2
    high=box(0,1);high['b'][5]=-.201
    bad=t.uncovered_chords(dict(cells=[low,high]),[dict(root_xyz_m=[.5,0,z]) for z in (0,1)])
    assert abs(bad[0][1]-.000998)<1.e-10
def test_invalid_normal():
    cell=box(0,1);cell['A'][2]=[0,0,0]
    with pytest.raises(ValueError,match='halfspaces'):t.uncovered_chords(dict(cells=[cell]),rows([0.,.5]))
@pytest.mark.parametrize('coords',[[0.],[0.,np.nan],[float('inf'),1.]])
def test_invalid_input(coords):
    with pytest.raises(ValueError,match='motion'):t.uncovered_chords(dict(cells=[box(0,1)]),rows(coords))
def test_reject_physical_gap(monkeypatch):
    calls=[]
    def propose(spec,r,env,overlap,seam_m):
        calls.append(seam_m)
        return dict(cells=[box(0,.20),box(.21,1.)],outline={'method':'shared_cross_sections_v2'}),r
    monkeypatch.setattr(t,'smooth_outline',propose)
    with pytest.raises(ValueError,match='uncovered at state 0'):t.continuous_outline({},rows([0.,1.]),{})
    assert calls==[.001,.002,.004,.008]
def test_preserve_primary_width(monkeypatch):
    calls=[]
    def propose(spec,r,env,overlap,seam_m):
        calls.append(seam_m);return dict(cells=[box(0.,1.)]),r
    monkeypatch.setattr(t,'smooth_outline',propose)
    t.continuous_outline({},rows([0.,1.]),{})
    assert calls==[.001]
def test_random_intervals():
    rng=np.random.default_rng(72137)
    for _ in range(240):
        intervals=[(0.,.1),(.9,1.)]+[tuple(sorted(a)) for a in rng.uniform(0.,1.,(8,2))]
        actual=t.uncovered_chords({'cells':[box(a,b) for a,b in intervals]},rows([0,1]))
        ends=sorted([0.,1.]+[min(1.,max(0.,v)) for a,b in intervals for v in (a-t.TOL_M,b+t.TOL_M)])
        expected=sum(y-x for x,y in zip(ends,ends[1:]) if not any(a-t.TOL_M<=(x+y)/2<=b+t.TOL_M for a,b in intervals))
        assert abs((actual[0][1] if actual else 0.)-expected)<=t.TOL_M
