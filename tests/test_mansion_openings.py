import json

import pytest

from legoscene.scene.structure import build_structure, complete_partition, plan_openings, validate_openings


@pytest.fixture
def scene():
    return build_structure({
        "boundary": {"polygon": [[0, 0], [8, 0], [8, 6], [0, 6]]},
        "nodes": [
            {"id": "main", "type": "main", "open_relation": "open", "polygon": [[0, 0], [4, 0], [4, 6], [0, 6]]},
            {"id": "hub", "type": "Entities", "open_relation": "open", "polygon": [[4, 0], [8, 0], [8, 3], [4, 3]]},
            {"id": "private", "type": "Entities", "open_relation": "door", "polygon": [[4, 3], [8, 3], [8, 6], [4, 6]]},
        ], "edges": [],
    }, wall_height=3, wall_thickness=.12)


def plan_for(scene):
    doors = []
    for wall in scene["walls"]:
        if len(wall["rooms"]) == 2:
            is_open = wall["rooms"] == ["hub", "main"]
            doors.append({"wall_id": wall["id"], "connection_type": "open" if is_open else "door",
                          "width_m": wall["length_m"] if is_open else .95,
                          "height_m": 3 if is_open else 2.1, "center_m": wall["length_m"] / 2})
    exterior = next(w for w in scene["walls"] if w["rooms"] == ["main"])
    doors.append({"wall_id": exterior["id"], "connection_type": "door", "width_m": .95,
                  "height_m": 2.1, "center_m": exterior["length_m"] / 2})
    return {"doors": doors, "windows": []}


def test_open_hub_can_have_doors_to_enclosed_neighbors(scene):
    validate_openings(scene, plan_for(scene), .225)


def test_required_doors_preserve_a_private_room_as_a_leaf():
    scene = build_structure({
        "boundary": {"polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]},
        "nodes": [
            {"id": "living", "type": "main", "polygon": [[0, 0], [2, 0], [2, 4], [0, 4]]},
            {"id": "bedroom", "polygon": [[2, 0], [4, 0], [4, 2], [2, 2]]},
            {"id": "bathroom", "polygon": [[2, 2], [4, 2], [4, 4], [2, 4]]}],
        "edges": [{"source": "living", "target": "bedroom"},
                  {"source": "bedroom", "target": "bathroom"}]},
        wall_height=3, wall_thickness=.12)
    assert scene["required_connections"] == [["bathroom", "bedroom"], ["bedroom", "living"]]


def test_two_open_rooms_require_open_connection(scene):
    plan = plan_for(scene)
    next(d for d in plan["doors"] if d["connection_type"] == "open")["connection_type"] = "door"
    with pytest.raises(ValueError, match="open"):
        validate_openings(scene, plan, .225)


def test_enclosed_room_cannot_lose_its_wall_to_an_open_connection(scene):
    plan = plan_for(scene)
    wall = next(w for w in scene["walls"] if w["rooms"] == ["hub", "private"])
    door = next(d for d in plan["doors"] if d["wall_id"] == wall["id"])
    door.update(connection_type="open", width_m=wall["length_m"], height_m=3)
    with pytest.raises(ValueError, match="door"):
        validate_openings(scene, plan, .225)


def test_full_width_door_and_full_height_window_match_mansion(scene):
    plan = plan_for(scene)
    exterior = next(w for w in scene["walls"] if w["rooms"] == ["main"])
    door = next(d for d in plan["doors"] if d["wall_id"] == exterior["id"])
    door.update(width_m=exterior["length_m"], center_m=exterior["length_m"] / 2, height_m=3)
    window_wall = next(w for w in scene["walls"] if w["rooms"] == ["private"])
    plan["windows"] = [{"wall_id": window_wall["id"], "width_m": window_wall["length_m"],
                        "center_m": window_wall["length_m"] / 2, "height_m": 3, "sill_m": 0}]
    validate_openings(scene, plan, .225)


def test_local_repairs_do_not_retry_entire_model_plan(scene, tmp_path):
    plan = plan_for(scene)
    plan["doors"] = [d for d in plan["doors"] if d["connection_type"] != "open"]
    plan["doors"][0]["width_m"] = 100
    exterior = next(w for w in scene["walls"] if w["rooms"] == ["main"])
    window_wall = next(w for w in scene["walls"] if w["rooms"] == ["private"])
    plan["windows"] = [
        {"wall_id": exterior["id"], "width_m": .5, "center_m": .5, "height_m": .5, "sill_m": 1},
        {"wall_id": window_wall["id"], "width_m": 1, "center_m": 1, "height_m": 1, "sill_m": 10},
        {"wall_id": "unknown", "width_m": 1, "center_m": 1, "height_m": 1},
    ]
    class LLM:
        calls = 0
        def chat(self, messages):
            self.calls += 1
            return json.dumps(plan)
    llm = LLM()
    result = plan_openings(scene, llm, tmp_path / "openings.json", .225)
    assert llm.calls == 1
    assert result["openings_validation"]["passed"]
    assert any(d["connection_type"] == "open" for d in result["doors"])
    assert len(result["windows"]) == 1
    assert result["windows"][0]["sill_m"] == 2
    assert result["openings_validation"]["repairs"]
    assert result["openings_validation"]["skipped"]
    assert (tmp_path / "openings.applied.json").is_file()


def test_invalid_json_falls_back_to_geometric_doors_without_windows(scene, tmp_path):
    class LLM:
        def chat(self, messages):
            return "unfinished reasoning"
    result = plan_openings(scene, LLM(), tmp_path / "openings.json", .225)
    assert result["openings_validation"]["source"] == "GEOMETRY_FALLBACK"
    assert result["openings_validation"]["passed"]
    assert result["doors"] and result["windows"] == []


def test_unfit_door_is_reported_without_ending_floor(scene, tmp_path):
    scene["required_connections"].append(["hub", "private"])
    for wall in scene["walls"]:
        if wall["rooms"] == ["hub", "private"]:
            wall["length_m"] = .3
    class LLM:
        def chat(self, messages):
            return '{"doors":[],"windows":[]}'
    result = plan_openings(scene, LLM(), tmp_path / "openings.json", .225)
    assert not result["openings_validation"]["passed"]
    assert result["openings_validation"]["skipped"]


def test_upstairs_has_no_exterior_door(scene, tmp_path):
    plan = plan_for(scene)
    scene["floor_index"] = 2
    class LLM:
        def chat(self, messages):
            return json.dumps(plan)
    result = plan_openings(scene, LLM(), tmp_path / "openings.json", .225)
    assert all(len(d["rooms"]) == 2 for d in result["doors"])
    assert result["openings_validation"]["passed"]


def test_landing_restrictions_remain_checked(scene):
    scene["core_access"] = {"private": {"allowed_wall_ids": []}}
    with pytest.raises(ValueError, match="landing"):
        validate_openings(scene, plan_for(scene), .225)


def test_unrealized_children_preserve_a_complete_parent_partition():
    scene = build_structure({
        "boundary": {"polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]},
                  {"id": "child", "type": "Entities", "polygon": []}], "edges": [],
    }, wall_height=3, wall_thickness=.12)
    assert [r["id"] for r in scene["rooms"]] == ["main"]
    assert scene["unrealized_rooms"][0]["id"] == "child"


def test_scene_pipeline_skips_missing_rooms_like_reference(tmp_path):
    from legoscene.assets.config import SceneConfig
    from legoscene.pipeline.state import PipelineState, Resources, make_config
    from legoscene.scene.pipeline import prepare_structures

    program = tmp_path / "program.json"
    program.write_text(json.dumps({"floor_height_m": 3, "floors": [{"index": 1}]}))
    floorplan = tmp_path / "floorplan.json"
    floorplan.write_text(json.dumps({"boundary": {"polygon": [[0, 0], [5, 0], [5, 5], [0, 5]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [5, 0], [5, 5], [0, 5]]},
                  {"id": "kitchen", "type": "Entities", "polygon": []}], "edges": []}))
    class LLM:
        def chat(self, messages):
            return ""
    state = PipelineState(make_config("apartment with kitchen"),
        {"run_dir": str(tmp_path), "program_json": str(program), "requirement": "apartment with kitchen",
         "floorplan_jsons": {1: str(floorplan)}}, Resources(llm=LLM(), scene_config=SceneConfig()))
    prepare_structures(state)
    assert state.portable["structure_results"]["1"]["status"] == "ok"
    assert [room["id"] for room in state.portable["scenes"][0]["rooms"]] == ["main"]


def test_grid_residual_is_joined_to_main_without_growing_core():
    floorplan = {"boundary": {"polygon": [[0, 0], [8, 0], [8, 6], [0, 6]]},
                 "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 6], [0, 6]]},
                           {"id": "stair", "type": "stair", "polygon": [[4, 0], [7, 0], [7, 5], [4, 5]]},
                           {"id": "office", "type": "Entities", "polygon": [[4, 5], [8, 5], [8, 6], [4, 6]]}],
                 "edges": []}
    fixed, repairs = complete_partition(floorplan)
    assert repairs[0]["room_id"] == "office"
    assert repairs[0]["added_area_m2"] == 5
    assert fixed["nodes"][1] == floorplan["nodes"][1]
    scene = build_structure(fixed, wall_height=3, wall_thickness=.12)
    assert sum(r["area"] for r in scene["rooms"]) == 48


def test_partition_completion_never_hides_overlap(scene):
    floorplan = {"boundary": scene["boundary"], "nodes": [
        {"id": "main", "type": "main", "polygon": [[0, 0], [6, 0], [6, 6], [0, 6]]},
        {"id": "office", "type": "Entities", "polygon": [[4, 0], [8, 0], [8, 6], [4, 6]]}], "edges": []}
    fixed, _ = complete_partition(floorplan)
    with pytest.raises(ValueError, match="Overlapping"):
        build_structure(fixed, wall_height=3, wall_thickness=.12)
