import copy
import json
import random
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from shapely.geometry import Polygon
from shapely.ops import unary_union

matplotlib.use("Agg")

from legoscene.layout import floorplan, seed_expand
from legoscene.pipeline import geometry, nodes
from legoscene.pipeline.graph import run_pipeline
from legoscene.pipeline.graph import _build_floorplan_graph
from legoscene.pipeline.state import PipelineState, Resources, make_config
from legoscene.planning import seeds
from legoscene.planning.cutting import _build_cut_sequence_from_topology


def test_spur_cleanup_still_detects_a_branch_attached_to_a_room_core():
    original = np.array([[2, 2, 2, 1], [2, 2, 1, 1], [1, 1, 1, 1]])
    assert seed_expand._detect_spurs(original, skip_ids={1}) == [(0, 2, 2)]


def test_topology_adjacency_accepts_corner_contact_like_reference():
    polygons = {"a": [[0, 0], [2, 0], [2, 2], [0, 2]],
                "b": [[2, 2], [4, 2], [4, 4], [2, 4]],
                "c": [[2, 0], [4, 0], [4, 2], [2, 2]]}
    assert seed_expand._topology_score(polygons, {"adjacency_pairs": [["a", "b"]]}, {}, 2) == 1
    assert seed_expand._topology_score(polygons, {"adjacency_pairs": [["a", "c"]]}, {}, 2) == 1


def test_seed_exclusion_keeps_reference_failure_in_a_small_parent():
    rooms = [seed_expand.RoomInfo(room_id=1, name="bedroom", ratio=.75),
             seed_expand.RoomInfo(room_id=2, name="bathroom", ratio=.25)]
    small = np.zeros((2, 2), dtype=int)
    with pytest.raises(ValueError, match="No empty cells"):
        seed_expand.sample_initial_positions(rooms, small, [(0, 0), (1, 1)])


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


@pytest.fixture
def planning_files(tmp_path):
    boundary = [[0, 0], [12, 0], [12, 12], [0, 12]]
    layout = {
        "boundary": {"polygon": boundary},
        "nodes": {
            "main": {"polygon": [[2, 0], [12, 0], [12, 12], [0, 12], [0, 2], [2, 2]], "area": 140},
            "stair": {"polygon": [[0, 0], [2, 0], [2, 2], [0, 2]], "area": 4},
        },
        "total_area": 140,
    }
    topo = {
        "nodes": [
            {"id": "hub", "type": "main", "area": 52, "open_relation": "open", "floor_material": "oak"},
            {"id": "zone", "type": "area", "area": 88},
            {"id": "office", "type": "Entities", "area": 44, "open_relation": "door"},
            {"id": "meeting", "type": "Entities", "area": 44, "open_relation": "open"},
            {"id": "stair_1", "type": "stair", "area": 4},
        ],
        "edges": [
            {"source": "hub", "target": "zone", "kind": "adjacent"},
            {"source": "hub", "target": "stair_1", "kind": "access"},
            {"source": "zone", "target": "office", "kind": "adjacent"},
            {"source": "zone", "target": "meeting", "kind": "adjacent"},
        ],
    }
    program = {
        "vertical_connectivity": {"method": "stair", "cores": [{"type": "stair", "x": [0, 2], "y": [0, 2]}]},
        "floors": [
            {"index": 1, "rooms": [{"id": "hub"}, {"id": "office"}, {"id": "meeting"}]},
            {"index": 2, "copy": 1},
        ],
    }
    write_json(tmp_path / "layout.json", layout)
    write_json(tmp_path / "topology.json", topo)
    write_json(tmp_path / "program.json", program)
    return layout, topo, program


def seed_response(round_id):
    if round_id == 1:
        items = [
            {"room_id": "hub", "x": [0, 4], "y": [0, 12], "area": 0.37},
            {"room_id": "zone", "x": [4, 12], "y": [0, 12], "area": 0.63},
        ]
    else:
        items = [
            {"room_id": "office", "x": [4, 12], "y": [6, 12], "area": 0.5},
            {"room_id": "meeting", "x": [4, 12], "y": [0, 6], "area": 0.5},
        ]
    return json.dumps(items)


def grow_prepared_floors(state):
    from langgraph.graph import START
    graph = _build_floorplan_graph(state.config)
    graph.edges.discard((START, "bootstrap_resources"))
    graph.set_entry_point("prepare_floor_1")
    result = graph.compile().invoke({"pipeline": state}, config={"recursion_limit": 1000})["pipeline"]
    result.portable["floorplan_jsons"] = {int(idx): info["floorplan_json"]
        for idx, info in result.portable["per_floor_results"].items()}
    return result


def test_seed_bbox_parsing_and_multimodal_request(tmp_path, planning_files):
    calls = []
    def chat(messages):
        calls.append(messages)
        return 'preface ```json\n' + json.dumps([
            {"room_id": "HUB", "x_range": [-5, 6], "y_bounds": [0, 30], "area": 0.4},
            {"room_id": "zone", "x": [5, 5], "y": [0, 5]},
            {"room_id": "unknown", "x": [0, 4], "y": [0, 4]},
        ]) + '\n```'
    result = seeds.generate_seed_plan_bbox(
        str(tmp_path / "layout.json"), "hub", ["hub", "zone"], tmp_path,
        topo_json=str(tmp_path / "topology.json"), llm=SimpleNamespace(chat=chat),
        requirement="office", round_index=2,
    )
    assert result["seeds"] == [{
        "room_id": "hub", "seed": [3.0, 6.0], "bbox": {"x": [0.0, 6.0], "y": [0.0, 12.0]},
        "area": 56.0, "area_ratio": 0.4, "reason": None,
    }]
    assert len(result["errors"]) == 2
    assert any(item["type"] == "image_url" for item in calls[0][1]["content"])
    text = next(item["text"] for item in calls[0][1]["content"] if item["type"] == "text")
    assert "cut/expand round 2" in text
    assert (tmp_path / "seed_prompt_round2.txt").exists()
    assert Path(result["context_png"]).read_bytes().startswith(b"\x89PNG")


def test_graph_floorplan_multiround_and_copy(tmp_path, monkeypatch, planning_files, capsys):
    layout, topo, program = planning_files
    for name in ("PORTABLE_RUN_NAME", "PORTABLE_OUTLINE_POOL_DIR", "PORTABLE_OUTLINE_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PORTABLE_NO_TIMESTAMP", "1")
    monkeypatch.chdir(tmp_path)
    outline_path = write_json(tmp_path / "outline.json", {"polygon": layout["boundary"]["polygon"]})
    responses = iter([json.dumps(program), json.dumps({"default_floor_material": "oak"}),
                      json.dumps(topo), seed_response(1), seed_response(2)])
    calls = []
    def chat(messages, **kwargs):
        calls.append(messages)
        return next(responses)
    monkeypatch.setattr(nodes, "OpenAIWrapper", lambda path: SimpleNamespace(chat=chat))
    random.seed(42)
    np.random.seed(42)
    cfg = make_config("office", floors=2, area=144, portable_outline_json_path=outline_path,
                      portable_topology_workers=1, seed_growth_trials=8, seed_growth_max_retries=1)
    state = run_pipeline(cfg)
    run_dir = Path(state.portable["root_run_dir"])
    first = state.portable["per_floor_results"]["1"]
    second = state.portable["per_floor_results"]["2"]
    assert len(calls) == 5
    assert second["copied_from"] == 1
    assert second["floorplan_json"] == str(run_dir / "floor_2/floorplan.json")
    assert Path(second["floorplan_json"]).read_bytes() == Path(first["floorplan_json"]).read_bytes()
    assert second["final_json"] == first["final_json"]
    assert not list((run_dir / "floor_2").glob("seed_*.json"))
    assert state.portable["floorplan_jsons"] == {1: first["floorplan_json"], 2: second["floorplan_json"]}
    assert state.portable["layout_json"] == str(run_dir / "temp/floor_2/floorplan.json")
    payload = json.loads(Path(first["floorplan_json"]).read_text())
    by_id = {node["id"]: node for node in payload["nodes"]}
    assert set(payload) == {"boundary", "nodes", "edges"}
    assert payload["boundary"]["polygon"] == layout["boundary"]["polygon"]
    assert by_id["zone"]["polygon"] == []
    assert by_id["hub"]["floor_material"] == "oak"
    assert by_id["hub"]["open_relation"] == "open"
    assert by_id["stair_1"]["open_relation"] == "door"
    assert Polygon(by_id["stair_1"]["polygon"]).area == 15
    assert sorted(Polygon(by_id["stair_1"]["polygon"]).bounds[2:]) == [3, 5]
    assert "main" not in by_id and "stair" not in by_id
    assert {"source": "hub", "target": "office", "kind": "adjacent"} in payload["edges"]
    polygons = [Polygon(by_id[rid]["polygon"]) for rid in ("hub", "office", "meeting", "stair_1")]
    assert all(poly.is_valid and poly.area > 0 for poly in polygons)
    assert unary_union(polygons).area == 144
    assert Path(first["final_png"]).read_bytes().startswith(b"\x89PNG")
    previous = json.loads((run_dir / "temp/floor_1/round1_llm_expand.json").read_text())
    final = json.loads((run_dir / "temp/floor_1/round2_llm_expand.json").read_text())
    assert final["nodes"]["hub"] == previous["nodes"]["hub"]
    assert (run_dir / "temp/floor_1/seed_hints_llm_round2.json").exists()
    text = next(item["text"] for item in calls[-1][1]["content"] if item["type"] == "text")
    assert "cut/expand round 2" in text
    output = capsys.readouterr().out
    assert "[户型规划/种子规划 2/2][F1][zone] 开始" in output
    assert "[户型规划/几何生长 2/2][F1][zone]" in output
    assert "[户型规划/复用][F2] 复用 F1 户型" in output


@pytest.mark.parametrize("response", ["invalid JSON", "[]"])
def test_invalid_seed_response_keeps_original_geometry(tmp_path, planning_files, response):
    state = PipelineState(make_config("office", seed_growth_trials=1), {
        "run_dir": str(tmp_path), "layout_json": str(tmp_path / "layout.json"),
        "topology_json": str(tmp_path / "topology.json"),
        "cut_plan_by_floor": {1: {"rounds": [{"round": 1, "target_room_id": "hub", "children_room_ids": ["hub", "zone"]}]}},
    }, Resources(llm=SimpleNamespace(chat=lambda messages: response)))
    geometry.portable_llm_growth(state)
    assert state.portable["round1_topology_satisfied"] is False
    assert not (tmp_path / "growth_validation.json").exists()
    assert not (tmp_path / "floorplan.json").exists()
    assert (tmp_path / "seed_llm_round1_raw.txt").read_text() == response


def test_scene_growth_does_not_reject_reference_fallback(tmp_path, planning_files, monkeypatch):
    from legoscene.assets.config import SceneConfig
    layout, _, _ = planning_files
    state = PipelineState(make_config("office", seed_growth_trials=1), {
        "run_dir": str(tmp_path), "layout_json": str(tmp_path / "layout.json"),
        "topology_json": str(tmp_path / "topology.json"),
        "cut_plan_by_floor": {1: {"rounds": [{"round": 1, "target_room_id": "hub", "children_room_ids": ["hub", "zone"]}]}},
    }, Resources(llm=SimpleNamespace(chat=lambda messages: seed_response(1)), scene_config=SceneConfig()))
    def fallback(*args, **kwargs):
        result = {"nodes": kwargs["layout_with_cores"]["nodes"], "total_area": 140,
                  "topology_satisfied": False, "topology_score": None}
        Path(kwargs["out_json"]).write_text(json.dumps(result))
        return result
    monkeypatch.setattr(geometry, "search_best_growth", fallback)
    geometry.portable_llm_growth(state)
    assert Path(state.portable["final_json"]).is_file()
    assert state.portable["round1_topology_satisfied"] is False


def test_independent_floors_use_their_own_layout_and_topology(tmp_path, planning_files):
    layout, topo, program = planning_files
    program["floors"][1] = {"index": 2, "rooms": [{"id": "hub"}, {"id": "zone"}]}
    write_json(tmp_path / "program.json", program)
    second_layout = copy.deepcopy(layout)
    for node in second_layout["nodes"].values():
        node["polygon"] = [[x + 20, y] for x, y in node["polygon"]]
    second_layout["boundary"]["polygon"] = [[x + 20, y] for x, y in layout["boundary"]["polygon"]]
    second_topo = {"nodes": topo["nodes"][:2] + topo["nodes"][4:], "edges": topo["edges"][:2]}
    second_layout_path = write_json(tmp_path / "layout2.json", second_layout)
    second_topo_path = write_json(tmp_path / "topology2.json", second_topo)
    calls = []
    responses = iter([seed_response(1), seed_response(2), json.dumps([
        {"room_id": "hub", "x": [20, 24], "y": [0, 12], "area": 0.37},
        {"room_id": "zone", "x": [24, 32], "y": [0, 12], "area": 0.63},
    ])])
    def chat(messages):
        calls.append(messages)
        return next(responses)
    state = PipelineState(make_config("office", floors=2, seed_growth_trials=8, seed_growth_max_retries=1), {
        "root_run_dir": str(tmp_path), "run_dir": str(tmp_path), "floors": 2,
        "program_json": str(tmp_path / "program.json"), "layout_json": str(tmp_path / "layout.json"),
        "others_json": second_layout_path, "preferred_grid_size": 2,
        "topology_jsons": {1: str(tmp_path / "topology.json"), 2: second_topo_path},
        "cut_plan_by_floor": {1: _build_cut_sequence_from_topology(str(tmp_path / "topology.json")),
                              2: _build_cut_sequence_from_topology(second_topo_path)},
    }, Resources(llm=SimpleNamespace(chat=chat)))
    random.seed(42)
    np.random.seed(42)
    state = grow_prepared_floors(state)
    assert len(calls) == 3
    first = json.loads(Path(state.portable["floorplan_jsons"][1]).read_text())
    second = json.loads(Path(state.portable["floorplan_jsons"][2]).read_text())
    assert first["boundary"]["polygon"] == layout["boundary"]["polygon"]
    assert second["boundary"]["polygon"] == second_layout["boundary"]["polygon"]
    assert {n["id"] for n in second["nodes"]} == {"hub", "zone", "stair_1"}
    assert all(x >= 20 for n in second["nodes"] for x, y in n["polygon"])
    assert json.loads((tmp_path / "layout.json").read_text()) == layout
    assert json.loads(Path(second_layout_path).read_text()) == second_layout


def test_empty_cut_rounds_do_not_invent_a_final_growth_result(tmp_path, planning_files):
    layout, topo, _ = planning_files
    topo = {"nodes": [topo["nodes"][0], topo["nodes"][-1]], "edges": [topo["edges"][1]]}
    write_json(tmp_path / "topology.json", topo)
    state = PipelineState(make_config("office"), {
        "run_dir": str(tmp_path), "layout_json": str(tmp_path / "layout.json"),
        "topology_json": str(tmp_path / "topology.json"), "cut_plan_by_floor": {1: {"rounds": []}},
    })
    geometry.portable_llm_growth(state)
    floorplan.portable_build_floorplan(state)
    payload = json.loads(Path(state.portable["floorplan_json"]).read_text())
    assert next(n["polygon"] for n in payload["nodes"] if n["id"] == "hub") == []
    assert "final_json" not in state.portable and "final_png" not in state.portable
    assert not (tmp_path / "layout_final.json").exists()


def test_copy_floor_keeps_reference_routing_without_an_extra_guard(tmp_path, planning_files):
    _, _, program = planning_files
    program["floors"] = [{"index": 1, "copy": 2}, {"index": 2, "rooms": []}]
    write_json(tmp_path / "program.json", program)
    state = PipelineState(make_config("office", floors=2), {
        "root_run_dir": str(tmp_path), "floors": 2, "program_json": str(tmp_path / "program.json"),
        "topology_jsons": {1: str(tmp_path / "topology.json")},
    })
    with pytest.raises(RuntimeError, match="LLM growth requires layout_json"):
        grow_prepared_floors(state)
    assert state.portable["per_floor_results"]["1"]["copied_from"] == 2
