"""A U-turn on one horizontal landing between two opposing stair flights."""

from copy import deepcopy

import numpy as np
import pytest
import shapely as sh
from test_motion_height import body, recorded
from test_stair_sections import _tread

from legoscene.navigation.spatial.io import seal
from legoscene.navigation.spatial.landing_turns import round_landings
from legoscene.navigation.spatial.motion_height import apply_motion_height
from legoscene.navigation.spatial.stair_sections import expand_stair_sections
from legoscene.navigation.spatial.training_sections import refresh_sections
from legoscene.navigation.spatial.training_width import taper_width


def landing(descending=False):
    cells = [_tread(0, (0., 1.1), .15, (-.84, 1.))]
    for i in range(3):
        y = (-.3*(i+1), -.3*i)
        cells.append(_tread(2*i+1, y, .10-i*.05, (-1., 0.)))
        cells.append(_tread(2*i+2, y, .20+i*.05, (0., 1.)))
    env = seal({"cells": cells, "max_step_m": .06})
    t = np.linspace(0., np.pi, 65)
    path = np.vstack((np.linspace([-.48, -.88, .3], [-.48, -.01, .4], 45),
                      np.c_[-.48*np.cos(t), .01+.48*np.sin(t), np.full(len(t), .45)],
                      np.linspace([.48, -.01, .5], [.48, -.88, .6], 45)))
    task = "downstairs" if descending else "upstairs"
    nav, rows = recorded(path[::-1] if descending else path, *cells, task=task)
    nav = expand_stair_sections(nav, rows, env)
    nav, rows = apply_motion_height(nav, rows, body(len(rows)), [None]*len(rows))
    spec, rows = taper_width(nav, refresh_sections(nav, rows))
    return spec, rows, env


@pytest.mark.parametrize("descending", [True, False])
def test_rounded_turn_keeps_sections_and_respects_wall_and_step_edges(descending):
    inputs = landing(descending)
    before, original_rows, env = deepcopy(inputs)
    after, rows = round_landings(*inputs)
    assert inputs == (before, original_rows, env)
    assert (after, rows) == round_landings(*inputs)
    turn, = after["landing_turns"]
    parent = env["cells"][0]
    assert turn["environment_cell_id"] == parent["id"]
    first, stop = turn["segment_range"]
    for old, new in zip(original_rows, rows, strict=True):
        for key in ("left_clearance_m", "right_clearance_m", "height_m"):
            assert new[key] == pytest.approx(old[key], abs=1.e-6)
    old_polys, new_polys = [], []
    for a, b in zip(before["cells"], after["cells"], strict=True):
        if not first <= b["segment_index"] < stop:
            assert a == b
            continue
        for container in (b, parent):
            assert np.all(np.array(b["vertices"]) @ np.array(container["A"]).T <= np.array(container["b"]) + 1.e-6)
        assert b["floor_plane"] == a["floor_plane"] and b["ceiling_plane"] == a["ceiling_plane"]
        old_polys.append(sh.Polygon(a["footprint_xy_m"]))
        new_polys.append(sh.Polygon(b["footprint_xy_m"]))
        assert new_polys[-1].buffer(1.e-7).covers(old_polys[-1])
    assert sh.union_all(new_polys).length < sh.union_all(old_polys).length


@pytest.mark.parametrize("case", ["straight", "missing", "other_parent", "step", "jump", "slope"])
def test_unconfirmed_landings_are_left_alone(case):
    nav, rows, env = landing()
    mid = len(rows)//2
    if case == "straight":
        rows[-1]["root_xyz_m"][:2] = [.48, .88]
    elif case == "missing":
        rows[mid]["covered"] = False
    elif case == "other_parent":
        rows[mid]["environment_cell_id"] = env["cells"][1]["id"]
    elif case == "step":
        rows[mid]["support_z_m"] += .05
    elif case == "jump":
        for s in nav["segments"]:
            if s["kind"] == "stairs":
                s["kind"] = "jump"
    else:
        env["cells"][0]["support_plane"][0] = .1
    assert round_landings(nav, rows, env) == (nav, rows)


def test_environment_must_match_recording():
    nav, rows, env = landing()
    with pytest.raises(ValueError, match="environment"):
        round_landings(nav, rows, dict(env, identity="other"))
