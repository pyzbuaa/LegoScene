"""Measured local navigation labels, including time ambiguities and support edges."""
import numpy as np
import pytest

from legoscene.navigation.spatial.environment import _cell, locate_environment
from legoscene.navigation.spatial.io import seal
from legoscene.navigation.spatial.navigation_corridor import build_navigation_corridor


def prism(i=0, x=(-8., 8.), y=(-6., 6.), z=0., height=3.):
    footprint = np.array([[x[0], y[0]], [x[1], y[0]], [x[1], y[1]], [x[0], y[1]]])
    return _cell(i, footprint, np.array([0., 0., z]), height, False)


def build(points, *cells, task="flat"):
    env = seal({"cells": list(cells)})
    memberships = locate_environment(env, points)
    source = [dict(state_index=i, time_s=.02*i, root_xyz_m=list(map(float,p)),
                   containing_cell_ids=ids, covered=bool(ids))
              for i,(p,ids) in enumerate(zip(points, memberships))]
    spec, rows = build_navigation_corridor(env, source, task=task)
    assert [r["state_index"] for r in rows] == list(range(len(points)))
    assert all(a["covered"] == b["covered"] for a,b in zip(source, rows))
    assert all(np.diff([r["progress_m"] for r in rows]) >= 0)
    by_id = {c["id"]: c for c in cells}
    for c in spec["cells"]:
        parent = by_id[c["environment_cell_id"]]
        assert (np.asarray(c["vertices"]) @ np.asarray(parent["A"]).T <= np.asarray(parent["b"]) + 1e-6).all()
    return spec, rows


def test_short_walk_in_large_room_is_local_and_ordered():
    points = np.linspace([2., 3., .31], [.8, 3., .31], 150)
    nav, rows = build(points, prism())
    assert len(nav["segments"]) == len(nav["cells"]) == 3
    assert rows[0]["tangent_xy"] == [-1., 0.]
    assert rows[-1]["progress_m"] == pytest.approx(1.2)
    assert rows[-1]["containing_cell_ids"] != rows[0]["containing_cell_ids"]
    for c in nav["cells"]:
        assert c["width_m"] == pytest.approx(.70) and c["length_xy_m"] <= .66
    for a,b in zip(nav["cells"],nav["cells"][1:]):
        assert max(x[0] for x in b["vertices"]) - min(x[0] for x in a["vertices"]) == pytest.approx(.16)


def test_u_turn_same_position_different_progress_and_direction():
    line = np.linspace([0.,0.,.3],[1.,0.,.3],51)
    nav, rows = build(np.vstack([line,line[-1:],line[::-1]]),prism())
    assert rows[0]["tangent_xy"] == [1.,0.] and rows[-1]["tangent_xy"] == [-1.,0.]
    assert rows[0]["segment_index"] == 0 < rows[-1]["segment_index"]
    assert rows[0]["root_xyz_m"] == rows[-1]["root_xyz_m"]
    assert nav["path_length_xy_m"] == pytest.approx(2.)


def test_gap_has_no_manufactured_label_and_no_bridge():
    points = np.linspace([-.2,0.,.3],[.2,0.,.3],41)
    spec, rows = build(points, prism(x=(-3.,-.02)), prism(1,x=(.02,3.)))
    assert not rows[20]["covered"] and not rows[20]["containing_cell_ids"]
    assert len(spec["cells"]) == 2
    assert not locate_environment(spec,points)[20]


def test_stair_treads_preserve_distinct_elevations_and_full_narrow_width():
    points = np.linspace([.02,0.,.31],[.46,0.,.36],23)
    s, rows = build(points,prism(x=(0.,.25), y=(-.5,.5)),prism(1,x=(.25,.5), y=(-.5,.5),z=.05),task='upstairs')
    assert {c["support_plane"][2] for c in s["cells"]} == {0.,.05}
    assert all(c["width_m"] == 1. for c in s["cells"])
    assert all(r["covered"] for r in rows)


def test_table_is_clipped_by_legs_and_ceiling_and_never_borrowed_from_another_storey():
    points = np.linspace([-.4,0.,.22],[.4,0.,.22],41)
    s, _ = build(points,prism(y=(-.43,.42),height=.39),prism(1,z=3.2),task='under_table')
    assert all(c["height_m"] == .39 and c["width_m"] == .85 for c in s["cells"])
    assert all(c["environment_cell_id"] == "ENV0000" for c in s["cells"])


def test_stationary_samples_no_invented_direction():
    s, rows = build([[1.,1.,.31]]*5,prism())
    assert s["path_length_xy_m"] == 0.
    assert all(r["progress_m"] == 0. and r["tangent_xy"]==[0.,0.] for r in rows)


def test_segment_order_and_local_geometry_through_a_corner():
    xy = np.vstack([np.linspace([0.,0.,.3],[1.,0.,.3],51),np.linspace([1.,0.,.3],[1.,1.,.3],51)])
    spec, rows = build(xy, prism(x=(-2.,1.1), y=(-1.,.15)), prism(1, x=(.85,1.15), y=(0.,2.)))
    assert rows[5]["tangent_xy"] == [1.,0.] and rows[-5]["tangent_xy"] == [0.,1.]
    assert not locate_environment(spec,[[.8,.2,.3]])[0]
    for seg in spec["segments"]:
        start, end = seg["state_range"]
        assert all(r["segment_index"] == seg["segment_index"] for r in rows[start:end])

@pytest.mark.parametrize("delta", [-1,1])
def test_neighbouring_windows_share_one_record_boundary(delta):
    from legoscene.navigation.spatial.navigation_corridor import _windows
    seam = np.nextafter(.5, .5+delta)
    windows = [(0., seam, np.array([.25,0.]), np.array([1.,0.])),
               (.5, 1., np.array([.75,0.]), np.array([1.,0.]))]
    progress = np.array([0., min(seam,.5), .5, .75, 1.])
    rows = [{"containing_cell_ids":[]} for _ in progress]
    blocks = list(_windows(windows, progress, rows, {}, "flat", None))
    assert [i for left,right,*_ in blocks for i in range(left,right)]==list(range(5))


def test_grazing_tread_face_uses_original_membership_tolerance():
    from legoscene.navigation.spatial.navigation_profile import Profile
    cell = prism(x=(0.,1.))
    points = np.array([[-.61e-6, .12, .3]])
    rows = [dict(covered=True, containing_cell_ids=[cell["id"]])]
    profile = Profile(dict(cells=[cell]), rows, points, np.zeros(1), "flat")
    normal = np.array([.159, np.sqrt(1.-.159**2)])
    lo, hi, names = profile._sections(0,1,normal)[0]
    assert lo == 0. and hi > 0. and names == {cell["id"]}
    points[0,0] = -2.e-6
    with pytest.raises(ValueError, match="No connected section"):
        profile._sections(0,1,normal)
