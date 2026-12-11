"""Structure, door and floor-resume regression tests."""

import json

import pytest

from legoscene.assets.config import SceneConfig
from legoscene.pipeline.state import PipelineState, Resources, make_config
from legoscene.scene.pipeline import prepare_structures


class ReplayLLM:
    def __init__(self, door_plan="", window_plan=""):
        self.responses = [door_plan, window_plan]
        self.prompts = []

    def chat(self, messages):
        self.prompts.append(messages[0]["content"])
        return self.responses[len(self.prompts) - 1]


def structure_state(tmp_path, floorplan, llm):
    plan = tmp_path / "floor_1/floorplan.json"
    plan.parent.mkdir(parents=True)
    plan.write_text(json.dumps(floorplan))
    program = tmp_path / "building_program.json"
    program.write_text(json.dumps({"floor_height_m": 3.2, "floors": [{"index": 1}]}))
    return PipelineState(make_config("test building", floors=1),
        {"run_dir": str(tmp_path), "program_json": str(program), "requirement": "test building",
         "floorplan_jsons": {1: str(plan)}},
        Resources(llm=llm, scene_config=SceneConfig()))


def test_structure_skips_empty_rooms_and_does_not_complete_partition(tmp_path):
    floorplan = {"boundary": {"polygon": [[0, 0], [5, 0], [5, 5], [0, 5]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 5], [0, 5]]},
                  {"id": "kitchen", "type": "Entities", "polygon": []}], "edges": []}
    state = structure_state(tmp_path, floorplan, ReplayLLM())
    prepare_structures(state)
    scene = json.loads((tmp_path / "floor_1/structure.json").read_text())
    assert [r["id"] for r in scene["rooms"]] == ["main"]
    assert scene["rooms"][0]["vertices"] == floorplan["nodes"][0]["polygon"]
    assert scene["wall_height"] == 3.2
    assert not (tmp_path / "floor_1/floorplan.applied.json").exists()


def test_stair_doorframe_has_procedural_geometry_without_assets(tmp_path):
    floorplan = {"boundary": {"polygon": [[0, 0], [6, 0], [6, 3], [0, 3]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 3], [0, 3]]},
                  {"id": "stair_1", "type": "stair", "polygon": [[4, 0], [6, 0], [6, 3], [4, 3]]}],
        "edges": [{"source": "main", "target": "stair_1", "kind": "access"}]}
    llm = ReplayLLM("main | stair_1 | doorway | single | oak", "main | north | fixed | (150, 120) | 2 | 90")
    state = structure_state(tmp_path, floorplan, llm)
    prepare_structures(state)
    scene = json.loads((tmp_path / "floor_1/structure.json").read_text())
    assert len(llm.prompts) == 2
    assert "room 1 | room 2 | connection type | size | door style" in llm.prompts[0]
    assert "window base height (cm from floor)" in llm.prompts[1]
    stair_door = next(d for d in scene["doors"] if d["room1"] == "stair_1")
    assert (stair_door["connection_type"], stair_door["size"]) == ("doorframe", "double")
    assert stair_door["assetId"] is None and stair_door["holePolygon"]
    assert stair_door["procedural_geometry"]["width_m"] == 2.
    assert len(stair_door["doorSegment"]) == 2 and len(stair_door["doorBoxes"]) == 2
    assert scene["rooms"][0]["floorMaterial"] == {"name": None}
    assert scene["windows"][0]["quantity"] == 2
    assert scene["windows"][0]["assetId"] is None


def test_procedural_door_fit_failure_is_recorded_before_furniture(tmp_path):
    floorplan = {"boundary": {"polygon": [[0, 0], [6, 0], [6, 2], [0, 2]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 2], [0, 2]]},
                  {"id": "stair_1", "type": "stair", "polygon": [[4, 0], [6, 0], [6, 2], [4, 2]]}],
        "edges": [{"source": "main", "target": "stair_1", "kind": "access"}]}
    llm = ReplayLLM("main | stair_1 | doorframe | double | N/A")
    state = structure_state(tmp_path, floorplan, llm)
    prepare_structures(state)
    assert state.portable["structure_results"]["1"]["status"] == "error"
    assert "double opening needs 2.120 m" in state.portable["structure_results"]["1"]["error"]
    assert len(llm.prompts) == 1
    assert not (tmp_path / "floor_1/structure.json").exists()
    diagnostic = json.loads((tmp_path / "temp/floor_1/diagnostic.json").read_text())
    assert diagnostic["error_type"] == "ValueError"


@pytest.mark.parametrize("connection_type", ["doorway", "doorframe"])
@pytest.mark.parametrize("target", ["office", "exterior"])
def test_ordinary_and_exterior_doors_use_single_even_if_llm_requests_double(tmp_path, connection_type, target):
    floorplan = {"boundary": {"polygon": [[0, 0], [8, 0], [8, 2], [0, 2]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 2], [0, 2]]},
                  {"id": "office", "type": "Entities", "polygon": [[4, 0], [8, 0], [8, 2], [4, 2]]}],
        "edges": [{"source": "main", "target": "office", "kind": "access"}]}
    llm = ReplayLLM(f"main | {target} | {connection_type} | double | oak")
    state = structure_state(tmp_path, floorplan, llm)
    prepare_structures(state)
    assert state.portable["structure_results"]["1"]["status"] == "ok"
    scene = json.loads((tmp_path / "floor_1/structure.json").read_text())
    door = next(d for d in scene["doors"] if target in (d["room0"], d["room1"]))
    assert door["connection_type"] == ("doorway" if target == "exterior" else connection_type)
    assert door["size"] == "single"
    assert door["procedural_geometry"]["width_m"] == 1.
    assert door["procedural_geometry"]["height_m"] == 2.1
    assert door["procedural_geometry"]["frame_thickness_m"] == 0
    assert not door["procedural_geometry"]["frame_generated"]
    assert all(d["size"] == "single" for d in scene["doors"])
    assert "MUST use single (1m wide)" in llm.prompts[0]


def test_single_door_becomes_open_connection_when_shared_wall_is_too_short(tmp_path):
    floorplan = {"boundary": {"polygon": [[0, 0], [8, 0], [8, 1], [0, 1]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 1], [0, 1]]},
                  {"id": "office", "type": "Entities", "polygon": [[4, 0], [8, 0], [8, 1], [4, 1]]}],
        "edges": [{"source": "main", "target": "office", "kind": "access"}]}
    llm = ReplayLLM("main | office | doorway | double | oak")
    state = structure_state(tmp_path, floorplan, llm)
    prepare_structures(state)
    result = state.portable["structure_results"]["1"]
    assert result["status"] == "ok"
    scene = json.loads((tmp_path / "floor_1/structure.json").read_text())
    assert ["main", "office"] in scene["open_room_pairs"]
    assert len(scene["door_connection_fallbacks"]) == 1
    assert scene["door_connection_fallbacks"][0]["clear_width_m"] == pytest.approx(.88)
    assert not any({d["room0"], d["room1"]} == {"main", "office"} for d in scene["doors"])
    assert any(d["connection_type"] == "open" and set(d["rooms"]) == {"main", "office"}
               for d in state.portable["scenes"][0]["doors"])


def test_rebuilt_topology_routes_missing_links_through_adjacent_rooms():
    from legoscene.scene.architecture import topology
    floorplan = {"boundary": {"polygon": [[0, 0], [6, 0], [6, 2], [0, 2]]},
        "nodes": [{"id": rid, "type": "main" if rid == "main" else "office",
                   "polygon": [[i*2, 0], [(i+1)*2, 0], [(i+1)*2, 2], [i*2, 2]]}
                  for i, rid in enumerate(("main", "hall", "office"))]}
    original = {"nodes": floorplan["nodes"], "edges": [{"source": "main", "target": "office"}]}
    actual = topology.build_topology_from_floorplan(floorplan, original)
    assert {(edge["source"], edge["target"]) for edge in actual["edges"]} == {("main", "hall"), ("hall", "office")}
    assert all("path" in edge["sources"] for edge in actual["edges"])


def test_independent_floors_finish_when_another_floor_fails(tmp_path):
    from threading import Barrier
    floorplan = {"boundary": {"polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]}], "edges": []}
    barrier = Barrier(2)
    class LLM:
        def chat(self, messages):
            prompt = messages[0]["content"]
            if "designing the connections" in prompt:
                barrier.wait(timeout=5)
                if "This is Floor 1" in prompt:
                    raise RuntimeError("replayed floor 1 failure")
            return ""
    state = structure_state(tmp_path, floorplan, LLM())
    state.config.portable_floors = 2
    state.portable["floorplan_jsons"][2] = state.portable["floorplan_jsons"][1]
    prepare_structures(state)
    assert state.portable["structure_results"]["1"]["status"] == "error"
    assert state.portable["structure_results"]["2"]["status"] == "ok"
    assert [s["floor_index"] for s in state.portable["scenes"]] == [2]
    assert (tmp_path / "temp/floor_1/diagnostic.json").is_file()
    assert (tmp_path / "floor_2/structure.json").is_file()
    from legoscene.scene.pipeline import export_scene_node
    with pytest.raises(ValueError, match="failed structure floors"):
        export_scene_node(state)


def test_resume_standalone_floorplan_without_manifest(tmp_path, monkeypatch):
    from legoscene.scene import pipeline
    floorplan = {"boundary": {"polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]}], "edges": []}
    llm = ReplayLLM()
    state = structure_state(tmp_path, floorplan, llm)
    config_path = tmp_path / "config.json"
    config_path.write_text("{}")
    state.config.scene_config_path = str(config_path)
    state.config.empty_building = True
    monkeypatch.setattr(pipeline, "OpenAIWrapper", lambda path: llm)
    resumed = pipeline.resume_scene(state.config, tmp_path, until="structure")
    assert resumed.portable["structure_results"]["1"]["status"] == "ok"
    assert len(llm.prompts) == 2
    assert (tmp_path / "floorplans_manifest.json").is_file()
    assert not list((tmp_path / "floor_1").glob("scene_*.json"))
    assert (tmp_path / "temp/floor_1/scenes/scene_04_windows.json").is_file()
    assert (tmp_path / "temp/floor_1/topology_from_floorplan.json").is_file()
    assert (tmp_path / "temp/floor_1/scenes/raw_doorway_plan.txt").is_file()


def test_copied_floorplans_produce_independent_structure_outputs(tmp_path):
    floorplan = {"boundary": {"polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]}], "edges": []}
    class LLM:
        def chat(self, messages):
            return ""
    state = structure_state(tmp_path, floorplan, LLM())
    state.portable["floorplan_jsons"][2] = state.portable["floorplan_jsons"][1]
    prepare_structures(state)
    assert all(item["status"] == "ok" for item in state.portable["structure_results"].values())
    first = json.loads((tmp_path / "floor_1/structure.json").read_text())
    second = json.loads((tmp_path / "floor_2/structure.json").read_text())
    assert first["portable_floor_number"] == 1 and second["portable_floor_number"] == 2
    assert (tmp_path / "floor_1/floorplan.json").read_bytes() == (tmp_path / "floor_2/floorplan.json").read_bytes()
    assert first["rooms"] == second["rooms"]
    assert first["walls"] == second["walls"]
    manifest = json.loads((tmp_path / "floorplans_manifest.json").read_text())
    assert manifest["floorplan_jsons"]["2"] == str(tmp_path / "floor_2/floorplan.json")
