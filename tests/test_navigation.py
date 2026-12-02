import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError
from shapely.geometry import box

from legoscene.navigation.config import NavigationConfig, load_navigation_config
from legoscene.navigation.grid import build_navigation_map, connected_components, save_navigation_map


def agent_config(**proxy):
    return NavigationConfig.model_validate({"agent": {"id": "dog", "collision_proxy": {
        "radius_m": .15, "height_m": .3, **proxy}}, "navigation": {"resolution_m": .1}})


@pytest.mark.parametrize("proxy", [
    {"radius_m": 0}, {"height_m": -1}, {"height_m": float("nan")},
    {"type": "box"}, {"unknown": 1},
])
def test_invalid_agent_dimensions_are_rejected(proxy):
    with pytest.raises(ValidationError):
        agent_config(**proxy)


def test_config_roundtrip_identity_and_unknown_fields(tmp_path):
    config = agent_config()
    path = tmp_path / "navigation.json"
    path.write_text(json.dumps(config.model_dump()))
    assert load_navigation_config(path).identity() == config.identity()
    assert agent_config(height_m=.8).identity() != config.identity()
    for key, value in [("posture", "crouching"), ("vertical_margin_m", -1),
                       ("horizontal_margin_m", float("inf"))]:
        data = config.model_dump()
        data["agent"][key] = value
        with pytest.raises(ValidationError):
            NavigationConfig.model_validate(data)


def test_components_follow_checked_edges_in_both_directions():
    occupancy = np.array([[1, 1, 1], [1, 0, 1]], dtype=np.uint8)
    edges = np.zeros((2, 3, 2), dtype=bool)
    edges[0, 0, 1] = True
    edges[0, 1, 0] = True
    edges[0, 2, 1] = True
    labels = connected_components(occupancy, edges)
    assert labels[0, 0] == labels[1, 0] != labels[0, 1]
    assert labels[0, 1] == labels[0, 2] == labels[1, 2]
    assert labels[1, 1] == 0


def test_grid_preserves_thin_barrier_between_free_centers(tmp_path):
    # All sampled centers are free, but a thin barrier lies between two columns.
    queries = SimpleNamespace(support=box(-.2, 1, .2, 1.2), elevation=3,
                              is_pose_free=lambda point: True,
                              is_motion_free=lambda a, b: not (a[0] < 0 < b[0]))
    result = build_navigation_map(queries, agent_config())
    assert result["metadata"]["origin_xy_m"] == [-.2, 1.0]
    assert result["metadata"]["component_count"] == 2
    assert result["occupancy"].all()
    assert not result["edges"][:, 1, 0].any()
    assert not result["metadata"]["robot_traversal_verified"]
    save_navigation_map(result, tmp_path, {"rooms": [{"vertices": [[-.2, 1], [.2, 1], [.2, 1.2], [-.2, 1.2]]}]})
    assert np.array_equal(np.load(tmp_path / "edges.npy", allow_pickle=False), result["edges"])
    assert json.loads((tmp_path / "metadata.json").read_text())["elevation_m"] == 3
    assert (tmp_path / "preview.png").stat().st_size > 0


def test_empty_map_fails_instead_of_claiming_success():
    queries = SimpleNamespace(support=box(0, 0, 1, 1), elevation=0,
                              is_pose_free=lambda point: False)
    with pytest.raises(ValueError, match="No navigable"):
        build_navigation_map(queries, agent_config())


@pytest.fixture
def floor_stage():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom
    from legoscene.scene.usd import extruded_mesh, material

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    floor = "/World/Floor_1/Structure/Room_0/Floor"
    # Real hole in the USD floor, with deliberately different JSON room bounds.
    region = box(0, 0, 4, 4).difference(box(1.8, 1.8, 2.2, 2.2))
    appearance = material(stage, "/World/Materials/Test", (.5, .5, .5))
    extruded_mesh(stage, floor, region, 2.85, 3, appearance)
    scene = {"floor_index": 1, "elevation_m": 3,
             "rooms": [{"type": "main", "vertices": list(box(0, 0, 4, 4).exterior.coords)}]}
    return stage, scene


def test_support_uses_actual_usd_holes_and_elevation(floor_stage):
    from shapely.geometry import Point
    from legoscene.navigation.queries import inspect_floor

    stage, scene = floor_stage
    support, paths, _ = inspect_floor(stage, scene)
    assert support.covers(Point(1, 1)) and not support.covers(Point(2, 2))
    assert len(paths) == 1


@pytest.mark.parametrize("already_cached", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_physics_query_cleanup_preserves_caller_owned_stage(floor_stage, monkeypatch, already_cached, fail):
    from pxr import UsdUtils
    from legoscene.navigation import queries

    stage, scene = floor_stage
    cache = UsdUtils.StageCache.Get()
    owner_id = cache.Insert(stage) if already_cached else None
    cleaned = []
    simulation = SimpleNamespace(attach_stage=lambda value: True, simulate=lambda *args: None,
                                 fetch_results=lambda: None,
                                 detach_stage=lambda: cleaned.append(not stage.GetPrimAtPath(queries.PROBE_PATH)))
    stream = SimpleNamespace(create_subscription_to_push=lambda callback: SimpleNamespace(unsubscribe=lambda: None))
    monkeypatch.setitem(sys.modules, "omni.physx", SimpleNamespace(
        get_physx_interface=lambda: SimpleNamespace(get_error_event_stream=lambda: stream),
        get_physx_simulation_interface=lambda: simulation))

    def probe(stage, scene, config):
        prim = stage.DefinePrim(queries.PROBE_PATH, "Xform")
        return SimpleNamespace(prim_path=prim.GetPath(), verify_ready=lambda: None)

    monkeypatch.setattr(queries, "PhysxQueries", probe)
    try:
        with pytest.raises(RuntimeError) if fail else nullcontext():
            with queries.physics_queries(stage, scene, None):
                assert cache.GetId(stage).IsValid()
                if fail:
                    raise RuntimeError("query failed")
        assert cache.GetId(stage).IsValid() == already_cached
        assert cleaned == [True]
        if already_cached:
            assert not stage.GetPrimAtPath(queries.PROBE_PATH)
    finally:
        if owner_id is not None:
            cache.Erase(owner_id)


@pytest.mark.parametrize("damage", ["dynamic", "no_collision", "wrong_units", "missing_floor", "raised_floor"])
def test_invalid_usd_collision_setup_fails(floor_stage, damage):
    from pxr import Gf, UsdGeom, UsdPhysics
    from legoscene.navigation.queries import inspect_floor

    stage, scene = floor_stage
    floor = stage.GetPrimAtPath("/World/Floor_1/Structure/Room_0/Floor")
    if damage == "dynamic":
        UsdPhysics.RigidBodyAPI.Apply(floor)
    elif damage == "no_collision":
        UsdPhysics.CollisionAPI(floor).CreateCollisionEnabledAttr(False)
    elif damage == "wrong_units":
        UsdGeom.SetStageMetersPerUnit(stage, .01)
    elif damage == "raised_floor":
        mesh = UsdGeom.Mesh(floor)
        points = mesh.GetPointsAttr().Get()
        points[0] = Gf.Vec3f(0, 0, 3.1)
        mesh.GetPointsAttr().Set(points)
    else:
        stage.RemovePrim(floor.GetPath())
    with pytest.raises(ValueError):
        inspect_floor(stage, scene)


def test_body_proxy_is_not_a_collider_and_support_rejects_holes(floor_stage, monkeypatch):
    from pxr import UsdGeom, UsdPhysics
    from legoscene.navigation.queries import PhysxQueries, PROBE_PATH

    stage, scene = floor_stage
    # PhysicsSchemaTools is supplied by Isaac Sim, not the standalone usd-core wheel.
    monkeypatch.setitem(sys.modules, "pxr.PhysicsSchemaTools",
                        SimpleNamespace(encodeSdfPath=lambda path: (0, 0)))
    floor_hit = SimpleNamespace(collision="/World/Floor_1/Structure/Room_0/Floor",
                                position=(0, 0, 3), normal=(0, 0, 1))
    interface = SimpleNamespace(raycast_all=lambda *args: args[3](floor_hit))
    queries = PhysxQueries(stage, scene, agent_config(), interface=interface)
    assert queries.check_support((1, 1))
    assert not queries.check_support((2, 2))
    assert not queries.check_support((.05, 1))
    assert not queries.is_motion_free((1.5, 2), (2.5, 2))
    assert not stage.GetPrimAtPath(PROBE_PATH).HasAPI(UsdPhysics.CollisionAPI)
    assert UsdGeom.Mesh(stage.GetPrimAtPath(PROBE_PATH)).GetPointsAttr().Get()
    hits = [SimpleNamespace(collision=queries.floor_paths[0])]

    def sweep(*args):
        for hit in hits:
            if not args[-2](hit):
                break

    interface.sweep_shape_all = sweep
    assert queries.is_motion_free((.5, .5), (.6, .5)), "Ground contact is not a motion obstacle"
    hits.append(SimpleNamespace(collision="/World/Table/Leg"))
    assert not queries.is_motion_free((.5, .5), (.6, .5)), "Furniture hits must still block motion"
    tabletop_hit = SimpleNamespace(collision="/World/Table/Top", position=(0, 0, 3.005), normal=(0, 0, 1))
    interface.raycast_all = lambda *args: args[3](tabletop_hit)
    assert not queries.check_support((1, 1))
    with pytest.raises(ValueError, match="initialization"):
        queries.verify_ready()
    stage.RemovePrim(queries.prim_path)
    assert not stage.GetPrimAtPath(PROBE_PATH)
