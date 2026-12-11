import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from legoscene.planning.program import BuildingProgramPlanner
from legoscene.planning.topology import TopologyBubblePlanner
from legoscene.planning.room_policy import exclude_washrooms, is_washroom


@pytest.mark.parametrize("name", ["restroom", "public_restrooms", "bathroom-1", "wash_room",
                                  "toilet", "WC", "lavatory", "powder_room", "洗手间", "卫生间"])
def test_washroom_names_are_excluded(name):
    assert is_washroom({"id": name})


@pytest.mark.parametrize("name", ["office", "conference_room", "break_room", "bedroom", "laundry"])
def test_other_room_types_are_kept(name):
    assert not is_washroom({"id": name, "type": "Entities"})


@pytest.fixture
def program():
    return {"reasoning": "office", "floors": [
        {"index": 1, "rooms": [{"id": "lobby"}, {"id": "office"}, {"id": "restroom"},
                               {"id": "room_4", "name": "卫生间"}],
         "area_summary": {"sum_rooms": 100}},
        {"index": 2, "copy": 1},
    ]}


def test_program_excludes_washrooms_and_preserves_floor_copies(program):
    result = exclude_washrooms(program)
    assert result["floors"][0]["rooms"] == [{"id": "lobby"}, {"id": "office"}]
    assert "area_summary" not in result["floors"][0]
    assert result["floors"][1] == {"index": 2, "copy": 1}


def test_program_planning_excludes_washrooms_even_when_llm_returns_them(tmp_path, program):
    calls = []

    def chat(messages, **kwargs):
        calls.append(messages)
        return json.dumps(program)

    planner = BuildingProgramPlanner(str(tmp_path), llm=SimpleNamespace(chat=chat))
    planner.layout = {"nodes": {"main": {"area": 100}}}
    result = planner.ask_llm("office", 2, None)
    assert [r["id"] for r in result["floors"][0]["rooms"]] == ["lobby", "office"]
    assert "Do not create bathrooms" in calls[0][0]["content"]


def test_material_planning_also_filters_saved_room_programs(tmp_path, program):
    source = tmp_path / "program.json"
    source.write_text(json.dumps(program))
    calls = []

    def chat(messages, **kwargs):
        calls.append(messages)
        return json.dumps({"default_floor_material": "oak", "room_materials": {}})

    planner = BuildingProgramPlanner(str(tmp_path), llm=SimpleNamespace(chat=chat))
    result = planner.run_materials(str(source), "office", 2)
    assert [r["id"] for r in result["floors"][0]["rooms"]] == ["lobby", "office"]
    assert '"id": "restroom"' not in calls[0][-1]["content"][0]["text"]
    assert json.loads((tmp_path / "building_program.json").read_text()) == result


def test_topology_removes_invented_washrooms_and_their_edges(tmp_path, program):
    (tmp_path / "program.json").write_text(json.dumps(program))
    (tmp_path / "layout.json").write_text(json.dumps({"nodes": {"main": {
        "area": 100, "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
    }}}))
    topology = {"nodes": [{"id": "lobby", "type": "main", "area": 60},
                           {"id": "office", "type": "Entities", "area": 30},
                           {"id": "restroom", "type": "Entities", "area": 10}],
                "edges": [{"source": "lobby", "target": "office", "kind": "adjacent"},
                          {"source": "lobby", "target": "restroom", "kind": "adjacent"}]}
    calls = []

    def chat(messages, **kwargs):
        calls.append(copy.deepcopy(messages))
        return json.dumps(topology)

    planner = TopologyBubblePlanner(str(tmp_path), workers=1, llm=SimpleNamespace(chat=chat))
    results = planner.plan_from_program(str(tmp_path / "program.json"), str(tmp_path / "layout.json"))
    first = json.loads(Path(results[1]["json"]).read_text())
    second = json.loads(Path(results[2]["json"]).read_text())
    assert [r["id"] for r in first["nodes"]] == ["lobby", "office"]
    assert first["edges"] == topology["edges"][:1]
    assert first["nodes"][0]["area"] == 70
    assert second["nodes"] == first["nodes"]
    assert len(calls) == 1
    assert "Do not create bathrooms" in calls[0][0]["content"]
    assert '"id": "restroom"' not in calls[0][-1]["content"]


def test_export_validation_rejects_cached_washroom_geometry():
    from legoscene.scene.pipeline import validate_layout

    scene = {"rooms": [{"id": "restroom", "type": "Entities", "vertices": [[0, 0], [2, 0], [2, 2]]}],
             "floor_objects": [], "wall_objects": [], "small_objects": [], "floor_layout_source": "MANSION"}
    report = validate_layout(scene, SimpleNamespace())
    assert not report["passed"]
    assert report["errors"] == ["excluded_room:restroom"]


def test_resume_rejects_old_washroom_floorplans_before_loading_resources(tmp_path):
    from legoscene.pipeline.state import make_config
    from legoscene.scene.pipeline import resume_scene

    floorplan = tmp_path / "floorplan.json"
    floorplan.write_text(json.dumps({"nodes": [{"id": "restroom"}]}))
    (tmp_path / "floorplans_manifest.json").write_text(json.dumps({"floorplan_jsons": {"1": str(floorplan)}}))
    config = make_config("office", scene_config_path=str(tmp_path / "unused.json"))
    with pytest.raises(ValueError, match="Saved floorplan contains excluded washrooms"):
        resume_scene(config, tmp_path)
