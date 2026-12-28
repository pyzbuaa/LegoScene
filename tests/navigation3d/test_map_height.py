"""Minimum vertical clearance on the XYZ planning graph and its swept links."""
import numpy as np
import pytest

from legoscene.navigation.action_planner import ActionPlannerConfig
from legoscene.navigation.spatial.support_planner import plan_shortest_on_support
from legoscene.navigation.spatial.surface_graph import (
    BodyEnvelope, MIN_TURN_SPACE_M, Obstacles, Supports, make_graph, weighted_graph,
)


def panel(path, corners):
    xyz = np.asarray(corners, dtype=float)
    return dict(path=path, triangles=xyz[[[0, 1, 2], [0, 2, 3]]],
                low=xyz.min(0), high=xyz.max(0), closed=False)


def horizontal(path, x0, x1, y0, y1, z):
    return panel(path, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)])


@pytest.mark.parametrize("floor", [0., 3.2])
@pytest.mark.parametrize("threshold", [.32, .33])
@pytest.mark.parametrize(("offset", "free"), [(-.0001, False), (0., True), (.0001, True)])
def test_threshold_is_inclusive_relative_to_the_support_surface(floor, threshold, offset, free):
    height = threshold + offset
    board = horizontal("/Table", -.5, .5, -.5, .5, np.float32(floor + height))
    check = Obstacles([board], minimum_headroom_m=threshold)
    center = np.array([[0., 0., floor]])
    assert check.clearance(center, center, MIN_TURN_SPACE_M).item() is free
    assert check.clearance(center - [.8, 0., 0.], center + [.8, 0., 0.], MIN_TURN_SPACE_M).item() is free


def test_low_beam_blocks_an_edge_even_if_both_endpoints_fit():
    beam = horizontal("/Beam", -.01, .01, -.1, .1, .3199)
    check = Obstacles([beam], minimum_headroom_m=.32)
    endpoints = np.array([[-.5, 0., 0.], [.5, 0., 0.]])
    assert check.clearance(endpoints, endpoints, MIN_TURN_SPACE_M).all()
    assert not check.clearance(endpoints[:1], endpoints[1:], MIN_TURN_SPACE_M).item()
    assert not check.clearance(endpoints[1:], endpoints[:1], MIN_TURN_SPACE_M).item()


def test_planning_headroom_does_not_change_the_execution_envelope_or_side_clearance():
    board = horizontal("/Table", -.5, .5, -.5, .5, .33)
    envelope = BodyEnvelope(half_extent_m=(.36, .36, .10), clearance_m=.02,
                            root_band_m=(.17, .265), root_height_m=.22)
    p, q = np.array([[0., -1., 0.]]), np.array([[0., 1., 0.]])
    legacy = Obstacles([board], envelope)
    planning = Obstacles([board], envelope, minimum_headroom_m=.32)
    assert legacy.upper[2] == pytest.approx(.385)
    assert legacy.upper[:2] == planning.upper[:2]
    assert legacy.lower == planning.lower
    assert planning.clearance(p, q, MIN_TURN_SPACE_M).item()
    assert not legacy.clearance(p, q, MIN_TURN_SPACE_M).item()
    leg = panel("/Table/Leg", [(.43, 0., 0.), (.43, .1, 0.), (.43, .1, .33), (.43, 0., .33)])
    blocked = Obstacles([board, leg], envelope, minimum_headroom_m=.32)
    assert not blocked.clearance(p, q, MIN_TURN_SPACE_M).item()


def test_same_xy_on_two_floors_only_admits_the_route_with_enough_headroom():
    layers = [horizontal(f"/Walk/Floor{i}", -1., 1., -.25, .25, z)
              for i, z in enumerate((0., 3.2))]
    beams = [horizontal("/Table", -.04, .04, -.3, .3, .32),
             horizontal("/UpperTable", -.04, .04, -.3, .3, 3.2 + .3199)]
    objects = layers + beams
    supports = Supports(objects, ["/Walk/*"], .32)
    xyz, links = make_graph(supports, Obstacles(objects, minimum_headroom_m=.32), .2, .06, .32)
    graph, _ = weighted_graph(xyz, links, .2)
    for z, expected in [(0., "success"), (3.2, "no_path")]:
        a, b = [int(np.flatnonzero(np.isclose(xyz, [x, 0., z]).all(axis=1))[0]) for x in [-1., 1.]]
        result = plan_shortest_on_support(xyz, graph, a, b, ActionPlannerConfig())
        assert result["status"] == expected
        if expected == "success":
            assert result["distance_m"] == pytest.approx(2.)


@pytest.mark.parametrize("height", [0., -.5, .10, np.nan, np.inf, True, "0.32"])
def test_invalid_map_height_fails_closed(height):
    with pytest.raises(ValueError, match="headroom"):
        Obstacles([], minimum_headroom_m=height)
