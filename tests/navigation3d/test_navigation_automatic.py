import math

import numpy as np
import pytest

from legoscene.navigation.locomotion.build_corridor import collision_geometry, prism
from legoscene.navigation.locomotion.corridor import contains
from legoscene.navigation.spatial.auto_floor import lift_floor_episode
from legoscene.navigation.spatial.auto_stairs import sample_stair_route
from legoscene.navigation.spatial.geometry import overlap_portal


def collision_scene(tmp_path, *, wall=False):
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom, UsdPhysics

    scene = tmp_path / "floor.usda"
    stage = Usd.Stage.CreateNew(str(scene))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.Xform.Define(stage, "/World/Floor_1")
    floor = UsdGeom.Cube.Define(stage, "/World/Floor_1/Floor")
    floor.AddTranslateOp().Set((0, 0, -.05))
    floor.AddScaleOp().Set((20., 20., .05))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    if wall:
        obstacle = UsdGeom.Cube.Define(stage, "/World/Obstacle")
        obstacle.AddTranslateOp().Set((1., 0., .4))
        obstacle.AddScaleOp().Set((.1, .1, .2))
        UsdPhysics.CollisionAPI.Apply(obstacle.GetPrim())
    stage.GetRootLayer().Save()
    return scene


def test_lift_keeps_turn_and_endpoint(tmp_path):
    scene = collision_scene(tmp_path)
    objects, _ = collision_geometry(scene)
    path = [[0, 0, 0, 0], [.5, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, math.pi / 4],
            [1.5, .5, 0, math.pi / 4], [2, 1, 0, math.pi / 4]]
    route, cells = lift_floor_episode({"reference_states": path}, objects)
    assert route["waypoints"] == [[0, 0, 0], [1, 0, 0], [2, 1, 0]]
    assert overlap_portal(*cells)
    for index, (first, second) in enumerate(zip(route["waypoints"], route["waypoints"][1:])):
        assert all(contains(cells[index], point + [0, 0, .4]) for point in np.linspace(first, second, 25))


def test_lift_rejects_a_blocked_route(tmp_path):
    objects, _ = collision_geometry(collision_scene(tmp_path, wall=True))
    with pytest.raises(ValueError, match="Obstacle"):
        lift_floor_episode({"reference_states": [[0, 0, 0, 0], [2, 0, 0, 0]]}, objects)


def test_sample_stairs_connects_native_floor_endpoints(tmp_path):
    objects, _ = collision_geometry(collision_scene(tmp_path))

    def floor(index, elevation):
        occupancy = np.ones((3, 41), dtype=np.uint8)
        edges = np.ones((*occupancy.shape, 2), dtype=np.bool_)
        edges[:, -1, 0] = False
        edges[-1, :, 1] = False
        return {"occupancy": occupancy, "edges": edges, "metadata": {"floor_index": index,
                "elevation_m": elevation, "resolution_m": .1, "origin_xy_m": [-2.05, -.15]}}

    connector = {"id": "stairs", "task": "upstairs", "start_floor": 1, "goal_floor": 2,
                 "route": {"instruction": "Go upstairs.", "start_yaw": 0., "root_clearance_m": .4,
                           "waypoints": [[0., 0., 0.], [.5, 0., .5], [1., 0., 1.]]},
                 "corridor": {"cells": [prism("seed", "stair", (-.2, 1.2, -.2, .2), (1, 0), 0)],
                              "body_proxy_half_extent_m": [.32, .32, .10], "additional_clearance_m": .03}}
    route, cells, source = sample_stair_route(connector, floor(1, 0.), floor(2, 1.), objects,
                                              rng=np.random.default_rng(0), max_distance_m=.65)
    start, end = source["connector_waypoint_slice"]
    assert route["waypoints"][start:end] == connector["route"]["waypoints"]
    assert route["waypoints"][0][0] < -.2
    assert route["waypoints"][-1][0] > 1.2
    assert source["start"]["checked_grid_path"][-1] == source["start"]["sampled_cell"]
    assert source["goal"]["checked_grid_path"][-1] == source["goal"]["sampled_cell"]
    assert all(overlap_portal(a, b) for a, b in zip(cells, cells[1:]))


def test_prepare_keeps_native_floor_paths(tmp_path):
    from scripts.prepare_navigation_physics import prepare

    source = collision_scene(tmp_path)
    from pxr import Usd

    stage = Usd.Stage.Open(str(prepare(source, tmp_path / "prepared")))
    assert stage.GetPrimAtPath("/World/Floor_1/Floor")
    assert stage.GetPrimAtPath("/World/RaycastMesh")
