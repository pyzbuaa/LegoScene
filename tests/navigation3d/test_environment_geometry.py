"""Scene-level corridors over synthetic collision meshes, without Isaac or a robot model."""

from itertools import product

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from legoscene.navigation.spatial.environment import (
    EnvironmentBuilder,
    locate_environment,
    validate_environment,
)
from legoscene.navigation.spatial.io import identity, seal
from legoscene.navigation.spatial.surface_graph import BodyEnvelope, Obstacles, Supports


def mesh(path, vertices, faces, closed):
    points = np.asarray(vertices, dtype=float)
    return dict(
        path=path, triangles=points[np.asarray(faces)], closed=closed, low=points.min(0), high=points.max(0)
    )


def floor(x0, x1, y0, y1, z=0.0, slope=0.0):
    corners = [(x, y, z + slope * x) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return mesh("/Walk/Floor", corners, [[0, 1, 2], [0, 2, 3]], False)


def box(path, x, y, z):
    vertices = np.asarray(list(product(x, y, z)), dtype=float)
    return mesh(path, vertices, ConvexHull(vertices).simplices, True)


def build(objects, path, **settings):
    supports = Supports(objects, ["/Walk/*"], 0.32)
    builder = EnvironmentBuilder(supports, objects, **settings)
    return builder.build(path, scene_composition_sha256="e" * 64, route_waypoints_sha256=identity(path))


def test_different_execution_envelopes_keep_the_same_opening_and_ground_path():
    objects = [floor(-2.0, 2.0, -2.0, 2.0)]
    for i, sides in enumerate([(-2.0, -0.5), (0.5, 2.0)]):
        objects.append(box(f"/Wall/{i}", (-2.0, 2.0), sides, (0.0, 2.0)))
    path = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    start, end = np.array(path[:1]), np.array(path[1:])
    allowed, labels = [], []
    for half_width in (0.20, 0.55):
        checker = Obstacles(objects, BodyEnvelope(half_extent_m=(0.32, half_width, 0.10)))
        allowed.append(bool(checker.clearance(start, end, 0.0)[0]))
        labels.append(build(checker.objects, path))
    assert allowed == [True, False]
    assert labels[0] == labels[1]
    (cell,) = labels[0]["cells"]
    assert cell["width_m"] == pytest.approx(1.0, abs=3e-5)
    assert cell["length_xy_m"] == pytest.approx(4.0, abs=3e-5)


def test_subgrid_gap_is_not_filled_by_a_room_bounding_box():
    with pytest.raises(ValueError, match="Gap|unsupported"):
        build(
            [floor(0.0, 0.495, 0.0, 1.0), floor(0.505, 1.0, 0.0, 1.0)], [[0.05, 0.50, 0.0], [0.95, 0.50, 0.0]]
        )


def test_hole_outside_the_centerline_stays_empty():
    surfaces = [
        floor(0.0, 1.0, 0.0, 3.0),
        floor(2.0, 3.0, 0.0, 3.0),
        floor(1.0, 2.0, 0.0, 1.0),
        floor(1.0, 2.0, 2.0, 3.0),
    ]
    spec = build(surfaces, [[0.2, 0.5, 0.0], [2.8, 0.5, 0.0]])
    supported, hole = locate_environment(spec, [[1.5, 0.5, 0.2], [1.5, 1.5, 0.2]])
    assert supported and not hole


@pytest.mark.parametrize("reverse", [False, True])
def test_tread_dimensions_and_shared_boundary_in_both_directions(reverse):
    steps = [
        box(f"/Walk/Step{i}", (i * 0.28, (i + 1) * 0.28), (-0.5, 0.5), (-0.12, i * 0.05)) for i in range(4)
    ]
    path = [[0.14, 0.07, 0.0], [0.98, 0.07, 0.15]]
    spec = build(steps, path[::-1] if reverse else path)
    cells = spec["cells"]
    assert len(cells) == 4
    elevations = [c["support_plane"][2] for c in cells]
    assert np.diff(elevations) == pytest.approx([-0.05 if reverse else 0.05] * 3)
    for c in cells:
        assert c["width_m"] == pytest.approx(1.0, abs=3e-5)
        assert c["length_xy_m"] == pytest.approx(0.28, abs=3e-5)
        assert c["support_plane"][:2] == pytest.approx([0.0, 0.0])
    boundary, below_tread, outside = locate_environment(
        spec, [[0.28, 0.0, 0.3], [0.42, 0.1, 0.03], [0.42, 0.51, 0.3]]
    )
    assert len(boundary) == 2
    assert not below_tread and not outside


def test_vertical_jump_is_checked_across_actual_treads():
    surfaces = [floor(0.0, 1.0, 0.0, 1.0), floor(1.0, 2.0, 0.0, 1.0, 0.10)]
    with pytest.raises(ValueError, match="transition|supported level"):
        build(surfaces, [[0.1, 0.5, 0.0], [1.9, 0.5, 0.10]], max_step_m=0.06)


def test_near_aligned_stair_route_uses_full_supported_treads():
    steps = [box(f"/Walk/Step{i}", (i*.28,(i+1)*.28), (-.5,.5), (-.12,i*.05))
             for i in range(4)]
    spec = build(steps, [[.14,.03,0.], [.98,.04,.15]])
    assert all(cell["width_m"] > .01 for cell in spec["cells"])
    assert all(locate_environment(spec, [[x,.2,z+.2]])[0]
               for x,z in zip([.14,.42,.70,.98],[0.,.05,.1,.15]))


def test_under_table_has_local_length_width_and_soffit_height():
    table = "/Room/CoffeeTable/Hulls/"
    parts = [floor(-2.0, 2.0, -2.0, 2.0), box(table + "top", (-0.64, 0.64), (-0.3, 0.3), (0.4, 0.48))]
    for i, (x, y) in enumerate(product([-0.58, 0.58], [-0.25, 0.25])):
        parts.append(box(table + str(i), (x - 0.05, x + 0.05), (y - 0.05, y + 0.05), (0.0, 0.4)))
    spec = build(parts, [[0.0, -1.3, 0.0], [0.0, 1.3, 0.0]])
    passage = [c for c in spec["cells"] if c["ceiling_limited"]]
    assert passage
    for c in passage:
        assert c["width_m"] == pytest.approx(1.06, abs=3e-5)
        assert c["length_xy_m"] == pytest.approx(0.6, abs=3e-5)
        assert c["height_m"] == pytest.approx(0.4, abs=3e-5)
    approach, under, board, leg, exit_point = locate_environment(
        spec, [[0.0, -0.6, 1.0], [0.0, 0.0, 0.39], [0.0, 0.0, 0.44], [0.58, 0.25, 0.2], [0.0, 0.6, 1.0]]
    )
    assert approach and under and exit_point
    assert not board and not leg


@pytest.mark.parametrize("roof", [None, 6.0])
def test_unseen_ceiling_reports_survey_bound_only(roof):
    scene = [floor(-2.0, 2.0, -2.0, 2.0)]
    if roof is not None:
        scene.append(box("/Ceiling", (-2.0, 2.0), (-2.0, 2.0), (roof, roof + 0.1)))
    spec = build(scene, [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]], survey_height_m=3.0)
    (cell,) = spec["cells"]
    assert cell["height_m"] == spec["survey_height_m"] == 3.0
    assert cell["clearance_is_lower_bound"] and not cell["ceiling_limited"]


def test_ramp_follows_ground_plane_without_cutting_into_terrain():
    spec = build(
        [floor(0.0, 4.0, -1.0, 1.0, z=0.25, slope=0.2)],
        [[0.5, 0.1, 0.35], [3.5, 0.1, 0.95]],
        survey_height_m=2.0,
    )
    (cell,) = spec["cells"]
    assert cell["support_plane"] == pytest.approx([0.2, 0.0, 0.25])
    low, valid, high = locate_environment(spec, [[3.0, 0.0, 0.84], [3.0, 0.0, 0.86], [3.0, 0.0, 2.86]])
    assert not low and valid and not high
    assert cell["length_xy_m"] == pytest.approx(4.0, abs=3e-5)


def test_offset_beam_retains_the_high_center_and_wide_low_opening():
    scene = [floor(-2.0, 2.0, -1.0, 1.0), box("/Beam", (-2.0, 2.0), (0.4, 1.0), (0.65, 0.85))]
    spec = build(scene, [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    core, low, beam = locate_environment(spec, [[0.0, 0.0, 1.5], [0.0, 0.75, 0.5], [0.0, 0.75, 0.7]])
    assert core and low and not beam
    assert any(
        c["ceiling_limited"]
        and c["height_m"] == pytest.approx(0.65)
        and c["width_m"] == pytest.approx(2.0, abs=3e-5)
        for c in spec["cells"]
    )


def test_inconsistent_geometry_rejected_even_if_checksums_are_recomputed():
    spec = build([floor(-1.0, 1.0, -1.0, 1.0)], [[-0.6, 0.0, 0.0], [0.6, 0.0, 0.0]])
    spec["cells"][0]["width_m"] += 0.5
    spec["geometry_sha256"] = identity(spec["cells"])
    spec.pop("identity")
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_environment(seal(spec))


def test_disjoint_storeys_with_the_same_xy_footprint_stay_separate():
    surfaces = [floor(0.0, 3.0, 0.0, 2.0), floor(0.0, 3.0, 0.0, 2.0, z=2.8)]

    def at(z):
        return build(surfaces, [[0.5, 0.5, z], [2.5, 0.5, z]])

    lower, upper = at(0.0), at(2.8)
    assert lower["cells"][0]["height_m"] == pytest.approx(2.8)
    assert lower["cells"][0]["ceiling_limited"]
    assert upper["cells"][0]["support_plane"] == pytest.approx([0.0, 0.0, 2.8])
    assert not locate_environment(lower, [[1.0, 0.5, 3.0]])[0]
    assert not locate_environment(upper, [[1.0, 0.5, 1.0]])[0]


def test_a_single_corner_does_not_connect_two_floors():
    surfaces = [floor(0.0, 1.0, 0.0, 1.0), floor(1.0, 2.0, 1.0, 2.0)]
    with pytest.raises(ValueError):
        build(surfaces, [[0.5, 0.5, 0.0], [1.5, 1.5, 0.0]])


def test_floating_mesh_seam_does_not_add_a_fake_side_tier():
    scene = [floor(-2.0, 2.0, -1.0, 1.0), box("/Leg", (-2.0, 2.0), (0.4, 1.0), (0.00007, 0.85))]
    spec = build(scene, [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert all(cell["height_m"] > 0.001 and cell["width_m"] <= 1.40001 for cell in spec["cells"])


def test_wrong_ground_reference_at_endpoint_is_rejected():
    with pytest.raises(ValueError, match="supported level"):
        build([floor(-1.0, 1.0, -1.0, 1.0)], [[-0.6, 0.0, -0.08], [0.6, 0.0, 0.08]])
