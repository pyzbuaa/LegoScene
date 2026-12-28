"""Checks for A* with distance-only costs on the 3-D support graph."""

import math

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from legoscene.navigation.action_planner import ActionPlannerConfig
from legoscene.navigation.spatial.support_planner import plan_on_support, plan_shortest_on_support


def test_shortest_path_uses_height_and_ignores_clearance_weights_and_turn_costs():
    # Going over node 1 is shortest in XY and cheapest by edge weights. Its
    # vertical detour makes the path through node 2 shorter in XYZ.
    xyz = np.array([[0, 0, 0], [1, 0, 1], [1, .5, 0], [2, 0, 0]])
    graph = csr_matrix([[0, 1.5, 9, 0], [1.5, 0, 0, 1.5],
                        [9, 0, 0, 9], [0, 1.5, 9, 0]])
    weights = graph.data.copy()
    config = ActionPlannerConfig(turn_cost_m=100)
    assert plan_on_support(xyz, graph, 0, 3, config)["nodes"] == [0, 1, 3]
    result = plan_shortest_on_support(xyz, graph, 0, 3, config)
    assert result["nodes"] == [0, 2, 3]
    assert result["distance_m"] == result["cost_m"] == pytest.approx(math.sqrt(5))
    np.testing.assert_array_equal(graph.data, weights)


def test_no_partial_paths_when_limited_or_disconnected():
    xyz = np.array([[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 1]])
    graph = csr_matrix([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    config = ActionPlannerConfig()
    assert plan_shortest_on_support(xyz, graph, 0, 2, config, 2.)["nodes"] == [0, 1, 2]
    assert plan_shortest_on_support(xyz, graph, 0, 0, config)["status"] == "same_endpoint"
    for goal, limit in ((2, 1.99), (3, math.inf)):
        result = plan_shortest_on_support(xyz, graph, 0, goal, config, limit)
        assert result["status"] == "no_path" and "nodes" not in result
    limited = plan_shortest_on_support(xyz, graph, 0, 2, ActionPlannerConfig(max_expansions=1))
    assert limited == {"status": "expansion_limit", "expansions": 1}


def test_motion_search_prefers_turning_where_level_support_has_room():
    xyz = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.], [1.,1.,0.]])
    graph = csr_matrix([[0.,1.,1.,0.], [1.,0.,0.,1.], [1.,0.,0.,1.], [0.,1.,1.,0.]])
    factors = np.array([1., 12., 1., 1.])
    result = plan_on_support(xyz, graph, 0, 3, ActionPlannerConfig(), turn_factors=factors)
    assert result["nodes"] == [0,2,3]
    assert result["distance_m"] == pytest.approx(2.)


@pytest.mark.parametrize("limit_to_optimum", [False, True])
def test_metric_astar_agrees_with_independent_dijkstra_on_irregular_3d_network(limit_to_optimum):
    rng = np.random.default_rng(42)
    xyz = rng.normal(size=(80, 3))
    rows, cols = np.nonzero(rng.random((len(xyz), len(xyz))) < .08)
    graph = csr_matrix((rng.uniform(.1, 5, size=len(rows)), (rows, cols)), shape=(80, 80))
    metric = csr_matrix((np.linalg.norm(xyz[rows] - xyz[cols], axis=1), (rows, cols)), shape=(80, 80))
    config = ActionPlannerConfig()
    for start, goal in rng.integers(len(xyz), size=(50, 2)):
        if start == goal:
            continue
        optimum = dijkstra(metric, indices=start)[goal]
        limit = optimum if limit_to_optimum else math.inf
        result = plan_shortest_on_support(xyz, graph, start, goal, config, limit)
        if not np.isfinite(optimum):
            assert result["status"] == "no_path"
            continue
        path = result["nodes"]
        assert path[0] == start and path[-1] == goal
        assert all(graph[a, b] for a, b in zip(path, path[1:]))
        measured = np.linalg.norm(np.diff(xyz[path], axis=0), axis=1).sum()
        assert measured == pytest.approx(optimum, abs=1e-10)
        assert result["distance_m"] == pytest.approx(optimum, abs=1e-10)
