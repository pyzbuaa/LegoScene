import copy

import pytest
from shapely.geometry import box

from legoscene.assets.config import PlacementConfig, SceneConfig
from legoscene.procedural.models import ProceduralConfig
from legoscene.procedural.placement import place_objects
from legoscene.procedural.templates import generate_objects
from legoscene.scene.structure import build_structure


@pytest.fixture
def scene():
    vertices = list(box(0, 0, 10, 8).exterior.coords)[:-1]
    result = build_structure({"boundary": {"polygon": vertices}, "edges": [],
                              "nodes": [{"id": "main", "type": "main", "polygon": vertices}]},
                             wall_height=2.75, wall_thickness=.12)
    result.update(floor_index=1, elevation_m=0, floor_height_m=3)
    wall = next(w for w in result["walls"] if all(p[0] == 0 for p in w["segment"]))
    door = {"id": "entry", "wall_id": wall["id"], "rooms": ["main"], "width_m": 1,
            "height_m": 2.1, "center_m": 4, "center_xy_m": [0, 4], "connection_type": "door"}
    result["doors"] = [door]
    wall["openings"] = [{**door, "kind": "doors"}]
    return result


def spec(identifier, kind="box", position=(3, 3), parameters=None, **placement):
    return {"id": identifier, "type": kind, "parameters": parameters or {},
            "placement": {"room_id": "main", "position_xy_m": position, **placement}}


def test_placement_rotates_parts_and_applies_floor_elevation(scene):
    scene.update(floor_index=2, elevation_m=3)
    config = ProceduralConfig(objects=[spec("table", "table", floor=2, yaw_deg=90)])
    placed, report = place_objects(generate_objects(config), [scene], PlacementConfig())
    assert report["passed"] and not report["robot_traversal_verified"]
    assert placed[0].position_m == (3, 3, 3) and placed[0].yaw_deg == 90


def test_box_under_table_uses_parts_instead_of_whole_object_bbox(scene):
    config = ProceduralConfig(objects=[spec("table", "table"),
        spec("box", parameters={"width_m": .3, "depth_m": .3, "height_m": .2})])
    _, report = place_objects(generate_objects(config), [scene], PlacementConfig())
    assert report["passed"]


@pytest.mark.parametrize("change", ["wall", "door", "floor", "room", "overlap", "height"])
def test_invalid_placements_are_reported(scene, change):
    objects = [spec("box")]
    if change == "wall":
        objects[0]["placement"]["position_xy_m"] = [.1, 2]
    elif change == "door":
        objects[0]["placement"]["position_xy_m"] = [.5, 4]
    elif change == "floor":
        objects[0]["placement"]["floor"] = 2
    elif change == "room":
        objects[0]["placement"]["room_id"] = "missing"
    elif change == "overlap":
        objects.append(spec("second"))
    else:
        objects[0]["parameters"]["height_m"] = 3
    _, report = place_objects(generate_objects(ProceduralConfig(objects=objects)), [scene], PlacementConfig())
    assert not report["passed"] and report["errors"]


def test_threshold_binds_real_door_and_points_into_requested_room(scene):
    config = ProceduralConfig(objects=[{"id": "sill", "type": "threshold",
        "placement": {"room_id": "main", "door_id": "entry"}}])
    placed, report = place_objects(generate_objects(config), [scene], PlacementConfig())
    assert report["passed"]
    assert placed[0].position_m[0] > scene["wall_thickness"] / 2
    assert placed[0].position_m[1] == 4
    assert abs(placed[0].yaw_deg) == 90
    bad = copy.deepcopy(config)
    bad.objects[0].parameters["width_m"] = 2
    _, report = place_objects(generate_objects(bad), [scene], PlacementConfig())
    assert not report["passed"]


def test_external_assets_and_procedural_objects_are_mutually_exclusive():
    with pytest.raises(ValueError, match="procedural|assets"):
        SceneConfig.model_validate({"assets": {"metadata": "artvip.json"}, "procedural": {"objects": []}})
