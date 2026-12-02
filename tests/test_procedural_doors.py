"""Procedural door geometry shared by native placement and actual USD walls."""

import copy
import json
from types import SimpleNamespace

import pytest
from shapely.geometry import LineString, Point, Polygon

from legoscene.assets.config import GeometryConfig
from legoscene.scene.architecture.adapter import to_local_scene
from legoscene.scene.architecture.door_geometry import generate_door_geometry, load_scene_with_doors
from legoscene.scene.placement.floor_objects import FloorObjectGenerator
from legoscene.scene.structure import room_door_areas


def fixture(split_office=False):
    nodes = [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]},
             {"id": "office", "type": "Entities", "polygon": [[4, 0], [8, 0], [8, 4], [4, 4]]}]
    if split_office:
        nodes[1]["polygon"] = [[4, 0], [8, 0], [8, 2], [4, 2]]
        nodes.append({"id": "storage", "type": "Entities", "polygon": [[4, 2], [8, 2], [8, 4], [4, 4]]})
    rooms, walls = [], []
    for node in nodes:
        vertices = node["polygon"]
        rooms.append({"id": node["id"], "roomType": node["id"], "vertices": vertices,
                      "floorPolygon": [{"x": x, "y": 0., "z": z} for x, z in vertices],
                      "floor_design": "", "wall_design": ""})
        for i, (a, b) in enumerate(zip(vertices, vertices[1:] + vertices[:1])):
            walls.append({"id": f"wall|{node['id']}|{i}", "roomId": node["id"],
                          "segment": [a, b], "width": LineString([a, b]).length})
    door = {"id": "door|0|main|office", "assetId": None, "room0": "main", "room1": "office",
            "wall0": "wall|main|1", "wall1": "wall|office|3", "connection_type": "doorway",
            "size": "single", "style": "oak", "connectionSegment": [{"x": 4., "y": 0., "z": 0.},
                                                                        {"x": 4., "y": 0., "z": 2. if split_office else 4.}]}
    native = {"wall_height": 3., "rooms": rooms, "walls": walls, "doors": [door], "windows": [],
              "room_pairs": [["main", "office"]], "open_walls": {"segments": [], "openWallBoxes": []}}
    plan = {"boundary": {"polygon": [[0, 0], [8, 0], [8, 4], [0, 4]]}, "nodes": nodes}
    return native, plan


@pytest.mark.parametrize("size,width", [("single", 1.), ("double", 2.)])
@pytest.mark.parametrize("reverse", [False, True])
def test_native_and_local_openings_share_positions_and_dimensions(size, width, reverse):
    native, plan = fixture()
    native["doors"][0]["size"] = size
    if reverse:
        native["doors"][0]["connectionSegment"].reverse()
    settings = GeometryConfig()
    generate_door_geometry(native, settings)
    first = copy.deepcopy(native)
    generate_door_geometry(native, settings)
    assert native == first
    door = native["doors"][0]
    assert door["assetId"] is None
    assert not door["openable"] and not door["procedural_geometry"]["leaf_generated"]
    assert LineString(door["doorSegment"]).length == width
    assert door["holePolygon"][1]["y"] == 2.1
    local = to_local_scene(native, plan, 1, settings)
    result = local["doors"][0]
    assert result["center_xy_m"] == [4., 2.]
    assert (result["width_m"], result["height_m"]) == (width, 2.1)
    assert result["clear_width_m"] == pytest.approx(width)
    assert result["clear_height_m"] == pytest.approx(2.1)
    assert result["frame_thickness_m"] == 0
    assert not result["frame_generated"]
    assert result["source_id"] == door["id"]
    assert result["rooms"] == ["main", "office"]
    assert sum(len(w["openings"]) for w in local["walls"]) == 1
    assert native == first  # Backend conversion must not mutate saved native data.


def test_native_and_local_furniture_reserves_agree():
    native, plan = fixture()
    generate_door_geometry(native, GeometryConfig())
    local = to_local_scene(native, plan, 1, GeometryConfig())
    generator = FloorObjectGenerator(SimpleNamespace(database={}), lambda prompt: pytest.fail("Unexpected LLM call"))
    for room in native["rooms"]:
        assert sum(Polygon(room["vertices"]).covers(Polygon(box).centroid)
                   for box in native["doors"][0]["doorBoxes"]) == 1
        bounds_cm = [(x * 100, z * 100) for x, z in room["vertices"]]
        initial = generator.get_door_window_placements(native["doors"], [], bounds_cm, native["open_walls"], False)
        reserve = Polygon([(x / 100, z / 100) for x, z in initial["door-0"][2]])
        clipped = reserve.intersection(Polygon(room["vertices"]))
        actual = Polygon(room_door_areas(local, room["id"])[0]["polygon"])
        assert clipped.equals(actual)


@pytest.mark.parametrize("height", [2.1, 2.4])
def test_wall_selection_uses_opening_height_without_a_door_asset(height):
    from legoscene.scene.objects.selection import ObjectSelector
    native, _ = fixture()
    native["doors"][0]["assetPosition"] = {}
    generate_door_geometry(native, GeometryConfig(door_height_m=height))
    selector = ObjectSelector(SimpleNamespace(database={}), lambda prompt: pytest.fail("Unexpected LLM call"))
    for room in native["rooms"]:
        vertices = [(x * 100, z * 100) for x, z in room["vertices"]]
        state = selector.get_initial_state_wall(vertices, native)
        assert len(state) == 1
        low, high, *_ = next(iter(state.values()))
        assert low[1] == 0
        assert high[1] == pytest.approx(height * 100)
    assert native["doors"][0]["assetId"] is None


@pytest.mark.parametrize("change,error", [
    (lambda s: s["doors"][0].update(connectionSegment=None), "missing connectionSegment"),
    (lambda s: s["doors"][0].update(connectionSegment=[[4, 0], [4, 1]]), "opening needs"),
    (lambda s: s["doors"][0].update(connectionSegment=[[4, 0], [4, 0]]), "opening needs"),
    (lambda s: s["doors"][0].update(connectionSegment=[[3, 0], [3, 4]]), "not on wall0"),
    (lambda s: s["doors"][0].update(connectionSegment=[[4, 0], [4, 5]]), "not on wall0"),
    (lambda s: s["doors"][0].update(size="huge"), "unsupported connection"),
    (lambda s: s["doors"][0].update(room1="missing"), "unknown connected room"),
    (lambda s: s.update(wall_height=2.), "exceeds clear wall height"),
    (lambda s: s["doors"].append(copy.deepcopy(s["doors"][0])), "overlaps another opening"),
])
def test_bad_geometry_fails_explicitly(change, error):
    native, _ = fixture()
    change(native)
    with pytest.raises(ValueError, match=error):
        generate_door_geometry(native, GeometryConfig())


def test_double_door_never_silently_downgrades():
    native, _ = fixture()
    native["doors"][0].update(size="double", connectionSegment=[[4, 0], [4, 2]])
    with pytest.raises(ValueError, match="double opening needs 2.120 m"):
        generate_door_geometry(native, GeometryConfig())
    assert native["doors"][0]["size"] == "double"
    assert "doorSegment" not in native["doors"][0]


@pytest.mark.parametrize("exterior_first", [False, True])
def test_exterior_wall_faces_map_to_one_local_aperture(exterior_first):
    native, plan = fixture()
    wall = native["walls"][0]
    outside = {**wall, "id": wall["id"] + "|exterior", "roomId": "exterior",
               "segment": list(reversed(wall["segment"]))}
    native["walls"].append(outside)
    native["doors"][0].update(room0="main", room1="exterior", wall0=wall["id"], wall1=outside["id"],
                              connectionSegment=wall["segment"])
    if exterior_first:
        native["doors"][0].update(room0="exterior", room1="main", wall0=outside["id"], wall1=wall["id"])
    local = to_local_scene(native, plan, 1, GeometryConfig())
    assert local["doors"][0]["rooms"] == ["main"]
    assert local["doors"][0]["center_xy_m"] == [2., 0.]
    assert sum(len(w["openings"]) for w in local["walls"]) == 1


def test_unspecified_recovery_connection_becomes_a_single_frame():
    native, _ = fixture()
    native["doors"][0].update(connection_type=None, size=None)
    generate_door_geometry(native, GeometryConfig())
    door = native["doors"][0]
    assert door["connection_type"] is None and door["size"] is None
    assert door["procedural_geometry"]["connection_type"] == "doorframe"
    assert door["procedural_geometry"]["width_m"] == 1.


def test_saved_plan_upgrade_and_parameter_change_do_not_call_planner(tmp_path):
    native, _ = fixture()
    path = tmp_path / "structure.json"
    path.write_text(json.dumps(native))
    realized = load_scene_with_doors(path, GeometryConfig())
    first = path.read_bytes()
    assert realized["doors"][0]["style"] == "oak"
    assert load_scene_with_doors(path, GeometryConfig()) == realized
    assert path.read_bytes() == first
    changed = load_scene_with_doors(path, GeometryConfig(door_single_width_m=1.2))
    assert LineString(changed["doors"][0]["doorSegment"]).length == pytest.approx(1.2)
    assert changed["doors"][0]["procedural_geometry"]["clear_width_m"] == pytest.approx(1.2)


def test_failed_upgrade_keeps_saved_plan_unchanged(tmp_path):
    native, _ = fixture()
    native["doors"][0].update(size="double", connectionSegment=[[4, 0], [4, 2]])
    path = tmp_path / "structure.json"
    path.write_text(json.dumps(native))
    before = path.read_bytes()
    with pytest.raises(ValueError, match="double opening needs"):
        load_scene_with_doors(path, GeometryConfig())
    assert path.read_bytes() == before


@pytest.mark.parametrize("values", [{"door_frame_thickness_m": .5}, {"door_height_m": .04},
                                    {"door_single_width_m": float("nan")}])
def test_impossible_frame_configuration_is_rejected(values):
    with pytest.raises(ValueError):
        GeometryConfig(**values)


@pytest.mark.parametrize("split_office", [False, True])
def test_actual_usd_has_openings_without_doors_or_frames(tmp_path, split_office):
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from legoscene.scene.usd import export_scene, validate_architecture, wall_sections
    native, plan = fixture(split_office)
    settings = GeometryConfig(door_single_width_m=1.2, door_frame_thickness_m=.06)
    local = to_local_scene(native, plan, 1, settings)
    path = export_scene([local], None, settings, tmp_path / "scene.usda", None)
    stage = Usd.Stage.Open(path)
    root = "/World/Floor_1/Structure/door_0"
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    for name in ("Jamb_L", "Jamb_R", "Lintel", "Leaf"):
        assert not stage.GetPrimAtPath(root + "/" + name)
    assert validate_architecture(stage, [local], settings)["passed"]
    center = local["doors"][0]["center_xy_m"]
    # Check the actual exported colliders, including the opening's full width.
    colliders = [cache.ComputeWorldBound(prim).ComputeAlignedRange() for prim in stage.Traverse()
                 if prim.HasAPI(UsdPhysics.CollisionAPI)]
    for offset in (-.59, 0, .59):
        for height in (1., 2.09):
            point = Gf.Vec3d(center[0], center[1] + offset, height)
            assert not any(bounds.Contains(point) for bounds in colliders)
    assert any(bounds.Contains(Gf.Vec3d(*center, 2.2)) for bounds in colliders)
    for low, high, solids, _ in wall_sections(local):
        if low < 1. < high:
            assert not solids.covers(Point(center))
    assert sum(len(w["openings"]) for w in local["walls"]) == (2 if split_office else 1)
    assert not any(h.get("render_frame", True) for w in local["walls"] for h in w["openings"])
    # Opening data is also the actual landing-access input consumed by stairs.
    assert center == [4., 1. if split_office else 2.]


def test_resume_upgrades_structure_and_selection_without_replanning(tmp_path, monkeypatch):
    from legoscene.pipeline.state import make_config
    from legoscene.scene import pipeline
    native, plan = fixture()
    native["object_selection_plan"] = {r["id"]: {} for r in native["rooms"]}
    native["selected_objects"] = {r["id"]: {"floor": [], "wall": []} for r in native["rooms"]}
    folder = tmp_path / "floor_1"
    folder.mkdir()
    for name, data in (("structure.json", native), ("scene_selected.json", native), ("floorplan.json", plan)):
        (folder / name).write_text(json.dumps(data))
    for stage in ("structure", "objects"):
        (tmp_path / f"{stage}_summary.json").write_text(json.dumps({"1": {"status": "ok"}}))
    (tmp_path / "building_program.json").write_text("{}")
    config_path = tmp_path / "config.json"
    config_path.write_text("{}")
    requests = []
    def chat(messages):
        requests.append(messages[0]["content"])
        assert "assigning constraints" in requests[-1]
        return ""
    monkeypatch.setattr(pipeline, "OpenAIWrapper", lambda path: SimpleNamespace(chat=chat))
    monkeypatch.setattr(pipeline, "load_asset_catalog", lambda path: SimpleNamespace(records={}))
    result = pipeline.resume_scene(make_config("office", floors=1, scene_config_path=str(config_path)),
                                   tmp_path, until="layout")
    assert result.portable["floor_results"]["1"]["status"] == "ok"
    assert len(requests) == 2
    saved = [json.loads((folder / name).read_text()) for name in
             ("structure.json", "scene_selected.json", "scene_floor.json")]
    assert saved[0]["doors"] == saved[1]["doors"] == saved[2]["doors"]
    assert saved[1]["selected_objects"] == native["selected_objects"]
    assert result.portable["scenes"][0]["doors"][0]["center_xy_m"] == [4., 2.]
