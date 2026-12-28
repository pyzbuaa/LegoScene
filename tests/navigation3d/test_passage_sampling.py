"""Automatic low-passage endpoints use the graph and the actual collision meshes."""
from itertools import product

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from legoscene.navigation.spatial.geometry import certify_overhead_passage
from legoscene.navigation.spatial.passage_sampling import passage_candidates
from legoscene.navigation.spatial.surface_graph import BodyEnvelope


CROUCH = BodyEnvelope((.36, .36, .10), .02, (.17, .265), .22)
ROOT = "/World/Floor_2/Objects/F2_room_O004_coffee_table_1__F2_room_"


def box(path, x, y, z):
    v = np.array(list(product(x, y, z)), dtype=float)
    return dict(path=path, low=v.min(0), high=v.max(0), triangles=v[ConvexHull(v).simplices], closed=True)


def scene(clearance=.42):
    positions = np.array(list(product([0., .1], np.arange(-2., 2.01, .1), [0., 3.])))
    floors = {i: np.flatnonzero(positions[:, 2] == z) for i, z in [(1, 0.), (2, 3.)]}
    objects = [box(ROOT + "/Hulls/top", (-.8, .8), (-.3, .3), (3. + clearance, 3.55))]
    for j, x in enumerate([-.72, .72]):
        objects.append(box(ROOT + f"/Hulls/leg{j}", (x - .04, x + .04), (-.3, .3), (3., 3.42)))
    return positions, floors, objects


def sample(positions, floors, objects, envelope=CROUCH, minimum=0., maximum=5.):
    return list(passage_candidates(positions, floors, objects, envelope, np.random.RandomState(42),
                                   min_path_m=minimum, max_path_m=maximum))


def test_automatic_crossing_uses_existing_floor_nodes_and_reserves_pose_changes():
    positions, floors, objects = scene()
    pairs = sample(positions, floors, objects)
    assert pairs and pairs == sample(positions, floors, objects)
    assert len({(p["start"], p["goal"]) for p in pairs}) == len(pairs)
    assert {p["floor"] for p in pairs} == {2}
    assert {p["prim_path"] for p in pairs} == {ROOT}
    pair = pairs[0]
    assert pair["start"] in floors[2] and pair["goal"] in floors[2]
    path = positions[[pair["start"], pair["goal"]]]
    assert np.allclose(path[:, 0], 0.)
    assert abs(path[0, 1]) >= .3 + .38 + .04 + .80
    assert abs(path[1, 1]) >= .3 + .38 + .04 + .59
    opening = certify_overhead_passage(ROOT, path, objects, CROUCH)
    assert opening["floor_z_m"] == 3.
    assert opening["proxy_clearance_above_m"] == pytest.approx(.035)


def test_only_crouching_fits_and_insufficient_height_is_rejected():
    assert not sample(*scene(), envelope=BodyEnvelope())
    assert not sample(*scene(.38))
    assert not sample(*scene(.385))


@pytest.mark.parametrize("blocker", ["solid", "leg", "other"])
def test_table_name_or_center_ray_does_not_override_a_blocked_sweep(blocker):
    positions, floors, objects = scene()
    if blocker == "solid":
        objects = [box(ROOT, (-.8, .8), (-.3, .3), (3., 3.55))]
    elif blocker == "leg":
        objects.append(box(ROOT + "/Hulls/post", (.29, .31), (-.1, .1), (3., 3.42)))
    else:
        objects.append(box("/World/Chair", (-.15, .15), (-.8, -.7), (3., 3.6)))
    assert not sample(positions, floors, objects)


def test_reject_bowl_on_table_and_missing_under_table_nodes():
    positions, floors, objects = scene()
    bowl = ROOT.replace("coffee_table_1", "bowl_0_coffee_table_1")
    assert not sample(positions, floors, [dict(o, path=o["path"].replace(ROOT, bowl)) for o in objects])
    floors[2] = floors[2][abs(positions[floors[2], 1]) > .35]
    assert not sample(positions, floors, objects)


def test_crossing_honors_path_lengths_and_both_axes():
    positions, floors, objects = scene()
    idx = [1, 0, 2]
    positions = positions[:, idx]
    for obj in objects:
        for key in ("low", "high", "triangles"):
            obj[key] = obj[key][..., idx]
    assert not sample(positions, floors, objects, maximum=2.7)
    pairs = sample(positions, floors, objects, minimum=3.4, maximum=3.6)
    assert pairs
    for pair in pairs:
        start, goal = positions[[pair["start"], pair["goal"]]]
        assert start[1] == goal[1]
        assert 3.4 - 1e-8 <= abs(goal[0] - start[0]) <= 3.6 + 1e-8


def test_empty_upper_floor_cannot_make_its_table_a_goal_downstairs():
    positions, floors, objects = scene()
    floors[2] = []
    assert not sample(positions, floors, objects)
