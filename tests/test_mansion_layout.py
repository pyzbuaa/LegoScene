import json

import pytest

from legoscene.assets.config import PlacementConfig


def test_furniture_export_blocks_failed_layout_and_preserves_reports(tmp_path, monkeypatch):
    from legoscene.assets.config import SceneConfig
    from legoscene.pipeline.state import PipelineState, Resources, make_config
    from legoscene.scene import pipeline

    scene = {"floor_index": 1, "rooms": [{"id": "office"}]}
    monkeypatch.setattr(pipeline, "validate_layout", lambda *args: {"passed": False, "errors": ["navigation_failed:office"]})
    monkeypatch.setattr(pipeline, "build_vertical_geometry", lambda *args: None)
    monkeypatch.setattr(pipeline, "export_scene", lambda *args, **kwargs: str(tmp_path / "scene.usda"))

    class LLM:
        def chat(self, messages):
            parameters = {"floor": {"color": [.5, .5, .5], "roughness": .5},
                          "wall": {"color": [.8, .8, .8], "roughness": .5}}
            return json.dumps({**parameters, "room_materials": {"1/office": parameters}})

    state = PipelineState(make_config("office"), portable={"run_dir": str(tmp_path), "scenes": [scene]},
                          resources=Resources(scene_config=SceneConfig(), llm=LLM()))
    with pytest.raises(ValueError, match="validation failed: navigation_failed:office"):
        pipeline.export_scene_node(state)
    assert "scene_usd" not in state.portable
    assert json.loads((tmp_path / "scene.validation.json").read_text())["usd_written"] is False
    assert json.loads((tmp_path / "layout_validation.json").read_text())[0]["passed"] is False


def test_wall_placement_interface_is_noop(tmp_path):
    import copy
    from legoscene.scene.attachments import place_wall_objects

    room = {"id": "office", "vertices": [[0, 0], [4, 0], [4, 4], [0, 4]]}
    scene = {"wall_height": 3, "walls": []}
    objects = [{"object_name": "clock-0", "location": "wall",
                "dimensions_m": [.5, .4, .8], "front_axis": "+Y"}]
    floor_objects = [{"object_name": "desk-0"}]
    report = {"existing": "preserve"}
    before = copy.deepcopy((scene, room, objects, floor_objects, report))

    class LLM:
        def chat(self, messages):
            pytest.fail("Disabled wall placement must not call the LLM")

    directory = tmp_path / "wall_layout"
    assert place_wall_objects(scene, room, objects, floor_objects,
                              LLM(), directory, PlacementConfig(), report=report) == []
    assert place_wall_objects(scene, room, objects, floor_objects,
                              LLM(), directory, PlacementConfig()) == []
    assert (scene, room, objects, floor_objects, report) == before
    assert not directory.exists()


def test_layout_pipeline_keeps_floor_result_and_skips_wall_placement(tmp_path):
    from legoscene.assets.config import SceneConfig
    from legoscene.pipeline.state import PipelineState, Resources, make_config
    from legoscene.scene.pipeline import layout_scene_objects

    class LLM:
        def chat(self, messages):
            pytest.fail("Completed floor layout plus wall placeholder must not call the LLM")

    floor = {"roomId": "office", "object_name": "desk-0", "location": "floor"}
    wall = {"roomId": "office", "object_name": "clock-0", "location": "wall"}
    scene = {"floor_index": 1, "rooms": [{"id": "office", "type": "office"}],
             "selected_objects": [floor, wall], "floor_objects": [floor], "wall_objects": [wall]}
    state = PipelineState(make_config("office"),
        portable={"run_dir": str(tmp_path), "scenes": [scene], "floor_results": {"1": {"status": "ok"}}},
        resources=Resources(llm=LLM(), scene_config=SceneConfig()))
    layout_scene_objects(state)
    result = json.loads((tmp_path / "floor_1/scene.json").read_text())
    assert result["floor_objects"] == [floor]
    assert result["selected_objects"] == [floor, wall]
    assert result["wall_objects"] == []
    assert not (tmp_path / "temp").exists()


@pytest.mark.parametrize("width,depth,expected", [(3, 4, .2), (6, 7, .35), (11, 12, .4)])
def test_grid_density_follows_mansion_defaults(width, depth, expected):
    assert PlacementConfig().grid_size_m(width, depth) == expected
    assert PlacementConfig(grid_m=.25).grid_size_m(width, depth) == .25


@pytest.mark.parametrize("name", ["prepare_toilet_suite", "refine_small_objects", "generate_small_objects"])
def test_post_layout_interfaces_preserve_state_without_using_resources(tmp_path, name):
    import copy
    from legoscene.pipeline.state import PipelineState, make_config
    from legoscene.scene import pipeline

    class Resources:
        def __getattribute__(self, attribute):
            pytest.fail("Placeholder must not access models or assets: " + attribute)

    scene = {"floor_objects": [{"assetId": "toilet-suite", "rotation": {"y": 0}}],
             "object_selection_plan": {"office": {"desk": {"objects_on_top": [{"object_name": "book"}]}}},
             "small_objects": [{"object_name": "existing"}]}
    directory = tmp_path / "unused"
    state = PipelineState(make_config("office"),
        portable={"run_dir": str(directory), "scenes": [scene]}, scene=scene, resources=Resources())
    before = copy.deepcopy((state.scene, state.portable))
    assert getattr(pipeline, name)(state) is state
    assert (state.scene, state.portable) == before
    assert not directory.exists()


@pytest.mark.parametrize("empty_building", [False, True])
def test_usd_pipeline_runs_reserved_interfaces_after_stairs(monkeypatch, empty_building):
    from langgraph.graph import StateGraph
    from legoscene.pipeline.state import GraphState, make_config
    from legoscene.pipeline import graph
    from legoscene.scene import pipeline

    expected = ["structure", "objects", "layout", "stairs", "prepare_toilet_suite",
                "refine_small_objects", "generate_small_objects", "usd"]
    assert [name for name, _ in pipeline.SCENE_STAGES] == expected
    calls = []
    placeholders = {name: getattr(pipeline, name) for name in expected[4:7]}
    def action(name):
        def run(state):
            calls.append(name)
            return placeholders[name](state) if name in placeholders else state
        return run
    def floorplan(config):
        result = StateGraph(GraphState)
        result.add_node("after_floor_1", lambda state: state)
        result.set_entry_point("after_floor_1")
        result.set_finish_point("after_floor_1")
        return result
    monkeypatch.setattr(pipeline, "SCENE_STAGES", [(name, action(name)) for name in expected])
    monkeypatch.setattr(graph, "_build_floorplan_graph", floorplan)
    graph.run_pipeline(make_config("office", floors=1, empty_building=empty_building), until="usd")
    assert calls == [name for name in expected if not empty_building or name not in {"objects", "layout"}]
