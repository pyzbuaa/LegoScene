"""The measured corridor is a chain of convex pieces inside the original scene."""
from copy import deepcopy

import numpy as np
import pytest
from shapely import Polygon, union_all
from test_navigation_corridor import build, prism
from test_motion_height import body
from test_passage_sampling import scene
from legoscene.navigation.spatial.io import seal, verify_identity
from legoscene.navigation.spatial.motion_height import apply_motion_height
from legoscene.navigation.spatial.passage_sampling import PASSAGE_ENVELOPE, passage_candidates
from legoscene.navigation.spatial.training_width import taper_width
from legoscene.navigation.spatial.training_outline import smooth_outline, _limits, SIDE_RATE
from legoscene.navigation.spatial.training_sections import refresh_sections


@pytest.mark.parametrize('mode', ['curve','straight','stop','return','step'])
def test_outline_never_changes_support_or_recorded_states(mode):
    cells=[prism(0,x=(-2.,2.),y=(-1.5,1.5))]
    x=np.linspace(-1.,1.,161)
    y=np.zeros_like(x)
    z=np.full_like(x,.31)
    if mode=='curve': y=.45*np.sin(3*x)
    if mode=='return': x=-abs(x)
    if mode=='stop': x*=0.
    if mode=='step':
        cells=[prism(0,x=(-2.,0.)),prism(1,x=(0.,2.),z=.05)]
        z[x>0]+=.05
    env=seal({"cells":cells})
    nav,rows=build(np.c_[x,y,z],*cells,task='upstairs' if mode=='step' else 'flat')
    nav,rows=apply_motion_height(nav,rows,body(len(x)),[None]*len(x))
    nav,rows=taper_width(nav,refresh_sections(nav,rows))
    frozen=deepcopy((nav,rows,env))
    new,labels=smooth_outline(nav,rows,env)
    assert frozen==(nav,rows,env)
    assert verify_identity(new,new["schema_version"])==new
    assert smooth_outline(nav,rows,env)==(new,labels)
    assert refresh_sections(new,labels)==labels
    assert all(a['covered'] and all(a[k]==b[k] for k in ('root_xyz_m','height_mask','height_m','progress_m'))
               for a,b in zip(rows,labels,strict=True))
    for a,b in zip(new['segments'],new['segments'][1:]):
        if b['segment_index'] not in new['outline']['run_starts']:
            assert a['outline_end_xy_m']==b['outline_start_xy_m']
    for cell in new['cells']:
        parent=next(c for c in cells if c['id']==cell['environment_cell_id'])
        for constraint in [cell,parent]:
            assert (np.asarray(cell['vertices']) @ np.asarray(constraint['A']).T <=
                    np.asarray(constraint['b'])+1.e-6).all()
        poly=Polygon(cell['footprint_xy_m'])
        assert poly.is_valid and poly.area==pytest.approx(poly.convex_hull.area)
    assert union_all([Polygon(c['footprint_xy_m']) for c in new['cells']],grid_size=1.e-7).geom_type=='Polygon'
    with pytest.raises(ValueError,match="different environment"):
        smooth_outline(nav,rows,dict(env,identity='different'))


def test_outline_limits_use_metric_distance_not_dwell_time():
    x=np.array([0.,.55,.56,.56,.9,1.7])
    cap=np.array([[.5,.5],[.34,.35],[1.,1.],[.35,.34],[.45,.42],[.35,.35]])
    w=_limits(x,cap)
    assert np.all(w<=cap+1.e-8)
    assert np.all(abs(np.diff(w,axis=0))<=SIDE_RATE*np.diff(x)[:,None]+1.e-8)


def test_random_passage_varies_both_endpoints_reproducibly():
    positions,floors,objects=scene()
    def run(seed):
        stream=passage_candidates(positions,floors,objects,PASSAGE_ENVELOPE,np.random.RandomState(seed),
                                  min_path_m=1.,max_path_m=5.,random_endpoints=True)
        return [(r["start"],r["goal"]) for r in stream]
    pairs=run(50)
    assert run(50)==pairs and pairs!=run(51)
    assert len(pairs)==len(set(pairs))
    assert len(set(positions[a,1] for a,b in pairs))>2
    assert len(set(positions[b,1] for a,b in pairs))>2

def test_seam_overlap_in_passages_is_clipped_to_original_cells():
    x=np.linspace(-1.8,1.8,401)
    y=.25*np.sin(1.7*x)
    cell=prism(x=(-2.,2.),y=(-1.,1.))
    env=seal({"cells":[cell]})
    nav,rows=build(np.c_[x,y,np.full_like(x,.31)], cell, task="under_table")
    nav,rows=apply_motion_height(nav,rows,body(len(x)),[None]*len(x))
    nav,rows=taper_width(nav,refresh_sections(nav,rows))
    old,_=smooth_outline(nav,rows,env,overlap=False)
    new,labels=smooth_outline(nav,rows,env)
    assert old["outline"]["method"]=="shared_cross_sections_v1"
    assert new["outline"]["overlap_per_end_m"]==pytest.approx(.001)
    parents={p["id"]:p for p in nav["cells"]}
    pieces=[]
    for c in new['cells']:
        parent=parents[c["id"]]
        assert np.all(np.asarray(c["vertices"]) @ np.asarray(parent["A"]).T <= np.asarray(parent["b"])+1.e-6)
        pieces.append(Polygon(c["footprint_xy_m"]))
    assert all(r["covered"] for r in labels)
    for precision in (0.,1.e-7,1.e-6):
        assert union_all(pieces,grid_size=precision).geom_type=="Polygon"
