"""A landing refinement must leave the sampled turns on both floors intact."""
import numpy as np
import pytest

from legoscene.navigation.spatial.stair_geometry import center_switchback
from legoscene.navigation.spatial.surface_graph import Supports


def _surface(name, x0, x1, y0, y1, height):
    corners = np.array([[x0, y0, height], [x1, y0, height],
                        [x1, y1, height], [x0, y1, height]])
    return {"path": f"/Walk/{name}", "triangles": corners[np.array([[0, 1, 2], [0, 2, 3]])],
            "low": corners.min(axis=0), "high": corners.max(axis=0), "closed": False}


@pytest.mark.parametrize("reverse", [False, True], ids=["up", "down"])
def test_room_turns_survive_tread_and_landing_alignment(reverse):
    objects = [_surface("Landing", 0., 2., -1., 0., .5),
               _surface("LowerFloor", -4., 5., 5., 10., 0.),
               _surface("UpperFloor", -4., 5., 5., 10., 1.)]
    for n in range(10):
        objects.extend([_surface(f"Lower{n}", 1., 2., n * .5, (n + 1) * .5, .5 - n * .05),
                        _surface(f"Upper{n}", 0., 1., n * .5, (n + 1) * .5, .55 + n * .05)])
    supports = Supports(objects, ["/Walk/*"], .32)
    route = np.array([[4., 9., 0.], [4., 7., 0.], [1.8, 6., 0.],
                      [1.27, 4.8, .05], [1.27, -.2, .5], [.72, .05, .55], [.73, 5.1, 1.],
                      [.2, 6., 1.], [-3., 7., 1.], [-3., 9., 1.]])
    expected = np.array([[1.5, 4.75, .05], [1.5, .25, .5], [1.5, -.5, .5],
                         [.5, -.5, .5], [.5, .25, .55], [.5, 4.75, 1.]])
    if reverse:
        route, expected = route[::-1], expected[::-1]
    original = route.copy()
    adjusted = center_switchback(route, supports, .06, preserve_endpoints=True)
    assert adjusted is not None
    np.testing.assert_array_equal(route, original)
    np.testing.assert_array_equal(adjusted[:3], original[:3])
    np.testing.assert_array_equal(adjusted[-3:], original[-3:])
    np.testing.assert_allclose(adjusted[3:-3], expected)
    assert all(supports.supports_segment(a, b, .06) for a, b in zip(adjusted, adjusted[1:]))


def test_approach_is_rotation_invariant_and_keeps_the_room_endpoint():
    from legoscene.navigation.spatial.stair_geometry import _with_approach
    points = np.array([[0., 8., 0.], [1.5, 5.4, .05], [1.5, -3., 1.55]])
    adjusted = _with_approach(points, 1.2)
    np.testing.assert_allclose(adjusted[0], points[0])
    np.testing.assert_allclose(adjusted[-2:], points[-2:])
    np.testing.assert_allclose(adjusted[-3], [1.5, 6.6, 0.])
    angle = .7
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    np.testing.assert_allclose(_with_approach(points @ rotation, 1.2), adjusted @ rotation)


def test_shorter_end_extension_still_requires_real_body_clearance():
    from legoscene.navigation.spatial.surface_pipeline import fit_path
    from legoscene.navigation.locomotion.corridor import validate
    floor = _surface("Floor", -2., 4., -2., 2., 0.)
    supports = Supports([floor], ["/Walk/*"], .32)
    route = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]])
    def wall(x):
        vertices = np.array([[x, -1., 0.], [x, 2., 0.], [x, 2., 1.], [x, -1., 1.]])
        return {"path": "/Wall", "triangles": vertices[[[0, 1, 2], [0, 2, 3]]],
                "low": vertices.min(0), "high": vertices.max(0), "closed": False}
    _, cells = fit_path(route, supports, [floor, wall(1.46)], .06, keep_corners=True)
    validate({"schema_version": 1, "position_frame": "world_root_xyz_metres", "cells": cells})
    assert np.max(np.array(cells[0]['vertices'])[:, 0]) + .35 < 1.46
    with pytest.raises(ValueError, match="Unable to fit"):
        fit_path(route, supports, [floor, wall(1.34)], .06, keep_corners=True)
