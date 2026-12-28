import json

import numpy as np
import pytest

from legoscene.navigation.spatial.environment import _cell
from legoscene.navigation.spatial.navigation_geometry import clip_prism


def prism(plane=(0., 0., 0.), height=3.):
    corners = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    return _cell(0, corners, np.asarray(plane), height, False)


def check_halfspaces(cell, result):
    vertices = np.asarray(result["vertices"])
    for spec in (cell, result):
        residual = vertices @ np.asarray(spec["A"]).T - np.asarray(spec["b"])
        assert residual.max() <= 1e-6
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_oriented_window_not_room_sized():
    cell = prism()
    result = clip_prism(cell, [0., 0.], [0., 4.], .4, .12)
    assert result["length_xy_m"] == pytest.approx(.8)
    assert result["width_m"] == pytest.approx(.24)
    assert result["footprint_xy_m"] == [[-.12, -.4], [.12, -.4], [.12, .4], [-.12, .4]]
    assert result == clip_prism(cell, [0., 0.], [0., -1.], .4, .12)
    check_halfspaces(cell, result)


def test_rotated_intersection_is_an_octagon_and_preserves_sloped_ceiling():
    cell = prism((.1, -.2, 1.6), .41)
    result = clip_prism(cell, [0., 0.], [1., 1.], 1., 1.)
    assert len(result["footprint_xy_m"]) == 8
    assert len(result["A"]) == 10
    xyz = np.asarray(result["vertices"])
    assert xyz.shape == (16, 3)
    floor = .1 * xyz[:8, 0] - .2 * xyz[:8, 1] + 1.6
    np.testing.assert_allclose(xyz[:8, 2], floor, atol=1e-9)
    np.testing.assert_allclose(xyz[8:, 2], floor + .41, atol=1e-9)
    check_halfspaces(cell, result)


def test_window_clips_at_wall_without_shifting_centerline():
    cell = prism()
    result = clip_prism(cell, [.8, .95], [1., 0.], .6, .35)
    assert result["footprint_xy_m"] == [[.2, .6], [1., .6], [1., 1.], [.2, 1.]]
    assert result["length_xy_m"] == pytest.approx(.8)
    assert result["width_m"] == pytest.approx(.4)
    check_halfspaces(cell, result)


@pytest.mark.parametrize("center", [[2., 0.], [2., 2.], [4., 0.]])
def test_touching_an_edge_or_corner_and_disjoint_regions(center):
    assert clip_prism(prism(), center, [1., 0.], 1., 1.) is None


def test_degenerate_or_nonfinite_window():
    assert clip_prism(prism(), [0., 0.], [0., 0.], .3, .2) is None
    assert clip_prism(prism(), [0., 0.], [1., 0.], .3, 0.) is None
    with pytest.raises(ValueError, match="finite"):
        clip_prism(prism(), [0., 0.], [1., 0.], .3, np.nan)
