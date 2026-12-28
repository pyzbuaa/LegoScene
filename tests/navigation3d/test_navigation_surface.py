"""Regression tests for 3-D supports, raised obstacles and layer isolation."""
import numpy as np
from scipy.sparse.csgraph import dijkstra

from legoscene.navigation.spatial.surface_graph import (
    Obstacles, Supports, make_graph, weighted_graph,
)


def surface(name, xmin, xmax, ymin, ymax, z):
    corners = np.array([[xmin, ymin, z], [xmax, ymin, z], [xmax, ymax, z], [xmin, ymax, z]])
    return {"path": name, "triangles": corners[[[0, 1, 2], [0, 2, 3]]],
            "low": corners.min(0), "high": corners.max(0), "closed": False}


def test_overlapping_levels_are_distinct_until_joined_by_real_steps():
    base = surface("/Walk/Base", 0., 1., 0., 1., 0.)
    upper = surface("/Walk/Upper", 0., 1., 0., 1., 1.)
    tread = surface("/Walk/Tread", 1., 2., 0., 1., .05)
    objects = [base, upper, tread]
    supports = Supports(objects, ["/Walk/*"], .32)
    points, edges = make_graph(supports, Obstacles(objects), .2, .06, .32)
    graph, _ = weighted_graph(points, edges, .2)
    source = np.flatnonzero(np.isclose(points, [.4, .4, 0.]).all(axis=1))[0]
    target = np.flatnonzero(np.isclose(points, [1.6, .4, .05]).all(axis=1))[0]
    distance = dijkstra(graph, indices=source)
    assert np.isfinite(distance[target])
    assert np.isinf(distance[np.isclose(points[:, 2], 1.)]).all()
    assert np.any(np.isclose(points[:, 2], 1.))


def test_subgrid_support_gap_blocks_direct_crossing():
    objects = [surface("/Walk/A", 0., .48, 0., 1., 0.),
               surface("/Walk/B", .52, 1., 0., 1., 0.)]
    supports = Supports(objects, ["/Walk/*"], .32)
    assert not supports.supports_segment(np.array([.4, .5, 0.]), np.array([.6, .5, 0.]), .06)


def test_clear_endpoints_do_not_hide_an_elevated_obstacle_in_the_sweep():
    hanging_plate = surface("/Obstacle", .48, .52, 0., 1., .5)
    checker = Obstacles([hanging_plate])
    start, end = np.array([[0., .5, 0.]]), np.array([[1., .5, 0.]])
    assert checker.clearance(start, start, .06).item()
    assert checker.clearance(end, end, .06).item()
    assert not checker.clearance(start, end, .06).item()
    assert checker.clearance(start + [0., 0., 1.], end + [0., 0., 1.], .06).item()


def test_switchback_turn_uses_the_center_of_the_shared_xyz_landing():
    from legoscene.navigation.spatial.stair_geometry import center_switchback

    objects = [surface("/Walk/Landing", 0., 2., -1., 0., .5)]
    for n in range(10):
        objects.append(surface(f"/Walk/Lower{n}", 1., 2., n * .5, (n + 1) * .5, .5 - n * .05))
        objects.append(surface(f"/Walk/Upper{n}", 0., 1., n * .5, (n + 1) * .5, .55 + n * .05))
    supports = Supports(objects, ["/Walk/*"], .32)
    path = np.array([[1.28, 5., 0.], [1.27, 0., .5], [.72, .05, .55], [.73, 5., 1.]])
    adjusted = center_switchback(path, supports, .06)
    assert adjusted is not None
    assert np.allclose(adjusted[adjusted[:, 1] < 0], [[1.5, -.5, .5], [.5, -.5, .5]])
    assert np.allclose(adjusted[[0, -1], 0], [1.5, .5])


def test_large_step_is_rejected_even_if_both_heights_fit_reference_tolerance():
    objects = [surface("/Walk/Low", 0., .5, 0., 1., 0.),
               surface("/Walk/High", .5, 1., 0., 1., .10)]
    supports = Supports(objects, ["/Walk/*"], .32)
    assert not supports.supports_segment(np.array([0., .5, 0.]), np.array([1., .5, .10]), .06)


def test_stair_corridor_endpoints_use_real_tread_heights():
    from legoscene.navigation.spatial.stair_geometry import center_switchback

    objects = [surface("/Walk/Landing", 0., 2., -1., 0., .5)]
    for n in range(10):
        objects.append(surface(f"/Walk/Lower{n}", 1., 2., n * .5, (n + 1) * .5, .5 - n * .05))
        objects.append(surface(f"/Walk/Upper{n}", 0., 1., n * .5, (n + 1) * .5, .55 + n * .05))
    supports = Supports(objects, ["/Walk/*"], .32)
    path = np.array([[1.28, 5.8, 0.], [1.27, 4.8, .05], [1.27, -.2, .5],
                     [.72, .05, .55], [.73, 5.1, 1.], [.73, 5.8, 1.]])
    adjusted = center_switchback(path, supports, .06)
    for tread in ([1.5, 4.75, .05], [1.5, .25, .5], [.5, .25, .55], [.5, 4.75, 1.]):
        assert np.any(np.all(np.isclose(adjusted, tread), axis=1))
    assert supports.supports_segment(np.array([1.5, 4.75, .05]), np.array([1.5, .25, .5]), .06)


def test_long_corridor_keeps_local_clearance_outside_an_entrance_bottleneck():
    from legoscene.navigation.spatial.surface_pipeline import fit_path

    floor = surface("/Walk/Floor", -2., 2., -1., 11., 0.)
    vertices = np.array([[.6, 7., 0.], [.6, 8., 0.], [.6, 8., 1.], [.6, 7., 1.]])
    wall = {"path": "/Wall", "triangles": vertices[[[0, 1, 2], [0, 2, 3]]],
            "low": vertices.min(0), "high": vertices.max(0), "closed": False}
    objects = [floor, wall]
    supports = Supports(objects, ["/Walk/*"], .32)
    path = np.array([[0., 0., 0.], [0., 10., 0.]])
    waypoints, cells = fit_path(path, supports, objects, .06, keep_corners=True)
    assert np.array_equal(waypoints, path)
    assert len(cells) == 5
    assert np.isclose(np.array(cells[0]["vertices"])[:, 0].max(), .26)
    assert np.array(cells[3]["vertices"])[:, 0].max() <= .20 + 1e-8


def test_ascent_slowdown_keeps_the_calibrated_stair_entry_and_top_exit():
    from legoscene.navigation.spatial.surface_pipeline import ascent_speed_zones
    from legoscene.navigation.locomotion.run import route_speed
    import pytest
    path = np.array([[15.5, 6.8, 0.], [15.5, -3., 1.55], [15.5, -3.74, 1.6],
                     [14.5, -3.74, 1.6], [14.5, 5.4, 3.15], [14.5, 6.58, 3.2]])
    route = {'speed_zones': ascent_speed_zones(path, 2.24)}
    assert route_speed([15.5, -1.24, 1.55], route, .5) == .5
    assert route_speed([15.5, -1.51, 1.65], route, .5) == .4
    assert route_speed([14.5, 5.85, 3.51], route, .5) == .4
    with pytest.raises(ValueError):
        ascent_speed_zones(path, float('nan'))


def test_recovery_flight_scope_preserves_the_initial_deterministic_ascent():
    from legoscene.navigation.spatial.surface_pipeline import ascent_recovery_waypoints
    import pytest
    path = np.array([[15.5, 6.8, 0.], [15.5, -3., 1.55], [15.5, -3.74, 1.6],
                     [14.5, -3.74, 1.6], [14.5, 5.4, 3.15], [14.5, 6.58, 3.2]])
    assert ascent_recovery_waypoints(path, 1) == [1, 2, 4, 5]
    assert ascent_recovery_waypoints(path, 2) == [4, 5]
    assert ascent_recovery_waypoints(path, 3) == []
    with pytest.raises(ValueError):
        ascent_recovery_waypoints(path, 0)


def test_exact_endpoint_connects_to_its_supported_layer_only():
    import pytest

    from legoscene.navigation.spatial.surface_pipeline import endpoint_node

    objects = [surface("/Walk/Lower", 0., 1., 0., 1., 0.),
               surface("/Walk/Upper", 0., 1., 0., 1., 1.)]
    supports = Supports(objects, ["/Walk/*"], .32)
    obstacles = Obstacles(objects)
    positions = np.array([[.2, .2, 0.], [.4, .2, 0.], [.2, .2, 1.], [.4, .2, 1.]])
    edges = np.array([[0, 1], [2, 3]])
    xyz = [.273, .251, 0.]
    nodes, links, index = endpoint_node(positions, edges, xyz, supports, obstacles, .2, .06, "Start")
    assert nodes[index].tolist() == xyz
    assert {a for a, b in links if b == index} == {0, 1}
    with pytest.raises(ValueError, match="no supported"):
        endpoint_node(positions, edges, [.273, .251, .02], supports, obstacles, .2, .06, "Goal")


def test_heading_aware_xyz_search_respects_the_checked_edges():
    from legoscene.navigation.action_planner import ActionPlannerConfig
    from legoscene.navigation.spatial.support_planner import plan_on_support

    positions = np.array([[0., 0., 0.], [0., 1., 0.], [1., 1., .05], [1., 0., .1]])
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    graph, _ = weighted_graph(positions, edges, .14)
    result = plan_on_support(positions, graph, 0, 3, ActionPlannerConfig(), 4.)
    assert result["status"] == "success" and result["nodes"] == [0, 1, 2, 3]
    assert plan_on_support(positions, graph, 0, 3, ActionPlannerConfig(), 2.)["status"] == "no_path"


def test_low_opening_is_feasible_only_for_a_shorter_body_envelope():
    from legoscene.navigation.spatial.geometry import certify_overhead_passage
    from legoscene.navigation.spatial.surface_graph import BodyEnvelope

    floor = surface("/Walk/Floor", -2., 2., -2., 2., 0.)
    board = surface("/World/Table/Top", -.5, .5, -.6, .6, .4)
    low = BodyEnvelope(half_extent_m=(.32, .32, .09), clearance_m=.02,
                       root_band_m=(.17, .265), root_height_m=.22)
    path = np.array([[0., -1.2, 0.], [0., 1.2, 0.]])
    objects = [floor, board]
    assert not Obstacles(objects).clearance(path[:1], path[1:], .06)[0]
    assert Obstacles(objects, low).clearance(path[:1], path[1:], .06)[0]
    gate = certify_overhead_passage("/World/Table", path, objects, low)
    assert gate["axis"] == 1 and gate["direction"] == 1
    assert np.isclose(gate["proxy_clearance_above_m"], .025)
    # A box leg remains a blocking obstacle even in the crouched profile.
    corners = np.array([[0., -.5, 0.], [0., .5, 0.], [0., .5, .4], [0., -.5, .4]])
    leg = {"path": "/World/Table/Leg",
           "triangles": corners[[[0, 1, 2], [0, 2, 3]]],
           "low": corners.min(0), "high": corners.max(0), "closed": False}
    assert not Obstacles(objects + [leg], low).clearance(path[:1], path[1:], .06)[0]
