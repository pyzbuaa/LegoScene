"""Automatic low passages must certify standing, lowering and recovery."""
import math

import numpy as np
import pytest

from legoscene.navigation.locomotion.corridor import contains
from legoscene.navigation.locomotion.posture import posture_command
from legoscene.navigation.locomotion.run import validate_route
from legoscene.navigation.spatial.geometry import certify_overhead_passage, certify_seed
from legoscene.navigation.spatial.passage_posture import apply_passage_posture
from legoscene.navigation.spatial.surface_graph import BodyEnvelope


LOW = BodyEnvelope(half_extent_m=(.36, .36, .10), clearance_m=.02,
                   root_band_m=(.17, .265), root_height_m=.22)


def panel(path, xmin, xmax, ymin, ymax, z):
    pts = np.array([[xmin, ymin, z], [xmax, ymin, z], [xmax, ymax, z], [xmin, ymax, z]])
    return dict(path=path, triangles=pts[[[0, 1, 2], [0, 2, 3]]],
                low=pts.min(0), high=pts.max(0), closed=False)


def setup_crossing(axis=1, sign=1, z=0.):
    objects = [panel("/Floor", -4., 4., -4., 4., z), panel("/World/Table/Top", -.5, .5, -.5, .5, z+.4)]
    points = [[0., 0., z], [0., 0., z]]
    points[0][axis], points[1][axis] = -2.*sign, 2.*sign
    route = dict(instruction="Cross below the table", waypoints=points, start_yaw=math.atan2(
        points[1][1] - points[0][1], points[1][0] - points[0][0]))
    passage = certify_overhead_passage("/World/Table", points, objects, LOW)
    return route, passage, objects


@pytest.mark.parametrize("axis,sign,z", [(0, 1, 0.), (0, -1, 3.2), (1, 1, 3.2), (1, -1, 0.)])
def test_signed_crossings_and_three_certified_volumes(axis, sign, z):
    route, passage, objects = setup_crossing(axis, sign, z)
    cells = apply_passage_posture(route, passage, objects, LOW)
    validate_route(route)
    result = certify_seed("synthetic.usda", route, cells, task="flat", collision_objects=objects,
                          layer_hashes=[], body_half_extent_m=LOW.half_extent_m, clearance_m=LOW.clearance_m)
    assert result["static_geometry_check"]["passed"]
    assert len(cells) == 3 and route["overhead_passage"] == passage
    assert contains(cells[0], [*route["waypoints"][0][:2], z+.42])
    assert contains(cells[-1], [*route["waypoints"][1][:2], z+.30])
    assert contains(cells[1], [0., 0., z+.22]) and not contains(cells[1], [0., 0., z+.30])
    s = route["posture_schedule"]
    expected = ["approach", "lowering", "low", "rising", "exit"]
    offsets = []
    for phase, x in zip(expected, [-2., (s["lower_start"]+s["low_by"])/2, 0.,
                                      (s["raise_start"]+s["upright_by"])/2, 2.]):
        root = [0., 0., z+.22]
        root[axis] = x*sign
        actual, offset, speed = posture_command(s, root, .26)
        assert actual == phase
        assert speed == (.245 if phase in ("approach", "low") else .195)
        assert posture_command(s, root, .10)[2] == .10
        offsets.append(offset)
    assert offsets == pytest.approx([.035, -.0525, -.14, -.0525, .035])
    del s["entry"], s["leave"]  # legacy replay with only the command ramps
    validate_route(route)
    s["low_by"] += .5
    with pytest.raises(ValueError, match="differs"):
        validate_route(route)


@pytest.mark.parametrize("y", [-2., -1.25, 1.25, 2.])
def test_low_only_route_cannot_stand_or_transition_under_extra_panel(y):
    route, passage, objects = setup_crossing()
    objects.append(panel("/Other", -.5, .5, y-.05, y+.05, .44))
    with pytest.raises(ValueError, match="collision-free"):
        apply_passage_posture(route, passage, objects, LOW)
    assert "posture_schedule" not in route


@pytest.mark.parametrize("idx,coordinate,value", [(0, 1, -1.65), (1, 1, 1.45), (1, 0, .05), (0, 2, .01)])
def test_reject_missing_runup_recovery_and_nonaxial_paths(idx, coordinate, value):
    route, passage, objects = setup_crossing()
    route["waypoints"][idx][coordinate] = value
    with pytest.raises(ValueError):
        apply_passage_posture(route, passage, objects, LOW)
