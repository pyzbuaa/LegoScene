"""All routes preserve their selected supported path rather than recentering stairs."""
from types import SimpleNamespace

import numpy as np
import pytest

from legoscene.navigation.spatial import surface_pipeline as planner


@pytest.mark.parametrize("task", ["flat", "upstairs", "downstairs"])
def test_route_keeps_supported_turns_and_endpoints(task):
    path = np.array([[3., 6., 0.], [3., 5., .05], [3., -2., 1.55],
                     [2., -2., 1.55], [2., 5., 3.15], [1.92, 6.5, 3.2]])
    if task == "flat":
        path[:, 2] = 0.
    elif task == "downstairs":
        path = path[::-1].copy()
    allowed = [(tuple(a), tuple(b)) for a, b in zip(path, path[1:])]
    supports = SimpleNamespace(supports_segment=lambda a, b, step: (tuple(a), tuple(b)) in allowed)
    obstacles = SimpleNamespace(envelope=planner.BodyEnvelope(),
                                clearance=lambda a, b, margin: np.ones(len(a), dtype=bool))
    route, fitted = planner.supported_route(path, supports, obstacles, .06, task, {}, "Walk.", None)
    np.testing.assert_array_equal(fitted, path)
    np.testing.assert_array_equal(route["waypoints"], path)
    assert route["environment_margin_m"] == .05
    assert route.get("stair_edge_margin_m") == (None if task == "flat" else .10)
    assert "track_reference_segments" not in route


def test_safe_shortcut_is_shared_by_every_terrain():
    path = np.array([[0., 0., 0.], [1., 0., .05], [2., 0., .1]])
    supports = SimpleNamespace(supports_segment=lambda *a: True)
    obstacles = SimpleNamespace(envelope=planner.BodyEnvelope(),
                                clearance=lambda a, b, margin: np.ones(len(a), dtype=bool))
    route, fitted = planner.supported_route(path, supports, obstacles, .06, "upstairs", {}, "Walk.", None)
    np.testing.assert_array_equal(fitted, path[[0, -1]])
    np.testing.assert_array_equal(route["waypoints"], fitted)
