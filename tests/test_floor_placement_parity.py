"""Floor placement and measured-asset regression tests."""

import copy
import json
from types import SimpleNamespace

import pytest

from legoscene.scene.placement import placement_config
from legoscene.scene.placement.pipeline import apply_floor


DATABASE = {
    "desk": {"onFloor": True, "assetMetadata": {"boundingBox": {"x": .7, "y": .8, "z": .5}}},
    "chair": {"onFloor": True, "assetMetadata": {"boundingBox": {"x": .35, "y": .8, "z": .35}}},
    "huge": {"onFloor": True, "assetMetadata": {"boundingBox": {"x": 10., "y": 1., "z": 10.}}},
}


def native_scene(tmp_path, names=("desk-0",), vertices=None):
    vertices = vertices or [[0, 0], [2, 0], [2, 2], [0, 2]]
    return {"rooms": [{"id": "office", "roomType": "office",
                       "vertices": vertices, "floorPolygon": [{"x": x, "y": 0, "z": z} for x, z in vertices]}],
            "doors": [], "windows": [], "open_walls": {"openWallBoxes": [], "segments": []},
            "selected_objects": {"office": {"floor": [(n, n.rsplit("-", 1)[0]) for n in names], "wall": []}},
            "object_selection_plan": {"office": {n.rsplit("-", 1)[0]: {"quantity": sum(
                m.rsplit("-", 1)[0] == n.rsplit("-", 1)[0] for m in names), "placement_type": "single"} for n in names}},
            "debug_artifacts_dir": str(tmp_path)}


@pytest.mark.parametrize("annotation_height,measured_height", [
    (.9385711755071368, .9386278225865681),
    (1.031002506094279, 1.0321726854890585),
    (1.1877115445182256, 1.187808464230784),
    (1., .9),
    (1., 3.),
])
def test_measured_floor_assets_rest_on_floor_and_still_obey_ceiling(annotation_height, measured_height):
    from legoscene.assets.config import PlacementConfig
    from legoscene.scene.pipeline import validate_layout
    scene = {"rooms": [{"id": "office", "type": "Entities",
                        "vertices": [[0, 0], [4, 0], [4, 4], [0, 4]]}],
             "walls": [], "doors": [], "wall_objects": [], "small_objects": [],
             "wall_height": 2.75, "wall_thickness": .12,
             "selected_objects": [{"roomId": "office", "object_name": "chair-0",
                                   "assetId": "chair", "location": "floor",
                                   "dimensions_m": [.6, .6, measured_height]}]}
    native = {"floor_objects": [{"roomId": "office", "object_name": "chair-0",
                                 "position": {"x": 1.5, "y": annotation_height / 2, "z": 1.5},
                                 "rotation": {"y": 90}}]}
    before = copy.deepcopy((scene, native))
    result = apply_floor(scene, native)
    item = result["floor_objects"][0]
    assert item["base_z_m"] == 0.
    assert item["center_xy_m"] == [1.5, 1.5]
    assert item["yaw_deg"] == 270
    assert item["dimensions_m"] == [.6, .6, measured_height]
    report = validate_layout(result, PlacementConfig())
    assert report["passed"] == (measured_height <= scene["wall_height"])
    assert report["errors"] == ([] if measured_height <= scene["wall_height"] else ["invalid_height:chair-0"])
    assert (scene, native) == before


@pytest.mark.parametrize("x,z,expected", [(300, 400, 20), (600, 700, 35), (1100, 1200, 40)])
def test_original_grid_defaults(x, z, expected):
    config = placement_config.PlacementConfig()
    assert config.get_grid_size(x, z) == expected
    assert config.size_buffer == 10


def test_native_boundary_and_debug_images_outside_temp(tmp_path, monkeypatch):
    from legoscene.assets.config import SceneConfig
    from langgraph.graph import StateGraph
    from legoscene.pipeline.state import GraphState, PipelineState, Resources, make_config
    from legoscene.scene.placement.pipeline import add_floor_node
    monkeypatch.setenv("GRID_DEBUG", "1")
    state = PipelineState(make_config("office"), scene=native_scene(tmp_path),
                          resources=Resources(llm=SimpleNamespace(chat=lambda messages: "desk | edge"),
                                              scene_config=SceneConfig()))
    graph = StateGraph(GraphState)
    name = add_floor_node(graph, state, SimpleNamespace(database=DATABASE), 1, tmp_path)
    graph.set_entry_point(name)
    graph.set_finish_point(name)
    graph.compile().invoke({"pipeline": state})
    selected = json.loads((tmp_path / "floor_1/scene_selected.json").read_text())
    native = json.loads((tmp_path / "floor_1/scene_floor.json").read_text())
    assert "raw_object_constraint_llm" not in selected
    assert "floor_objects" not in selected
    assert native["raw_object_constraint_llm"]["office"] == "desk | edge"
    assert len(native["floor_objects"]) == 1
    assert (tmp_path / "temp/floor_1/floor_layout/debug_constraints_office.json").is_file()
    assert (tmp_path / "floor_1/floor_layout/grid_debug_room_office.png").is_file()
    assert not list((tmp_path / "temp").rglob("*.png"))
