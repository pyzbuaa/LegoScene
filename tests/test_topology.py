import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
from PIL import Image

from legoscene.pipeline import nodes
from legoscene.pipeline.graph import run_pipeline
from legoscene.pipeline.state import make_config
from legoscene.planning import prompts
from legoscene.planning.topology import TopologyBubblePlanner


def test_topology_does_not_add_hierarchy_retries(tmp_path, planning_files):
    program, layout = planning_files
    bad = {"nodes": [{"id": "lobby", "type": "main", "area": 40},
                     {"id": "counter", "type": "Entities", "area": 10},
                     {"id": "back", "type": "area", "area": 20},
                     {"id": "restroom", "type": "Entities", "area": 8}],
           "edges": [{"source": "lobby", "target": "counter"},
                     {"source": "counter", "target": "back"},
                     {"source": "back", "target": "restroom"}]}
    good = json.loads(json.dumps(bad))
    good["edges"][1]["source"] = "lobby"
    calls = []

    def chat(messages, **kwargs):
        calls.append(messages)
        return json.dumps(bad if len(calls) == 1 else good)

    planner = TopologyBubblePlanner(str(tmp_path), workers=1, llm=SimpleNamespace(chat=chat))
    result = planner.plan_from_program(str(tmp_path / "program.json"), str(tmp_path / "layout.json"))
    assert len(calls) == 1
    saved = json.loads(Path(result[1]["json"]).read_text())
    assert saved["edges"][1]["source"] == "counter"
    assert (tmp_path / "topology_raw_floor_1.txt").is_file()
    assert not (tmp_path / "topology_raw_floor_1_retry_1.txt").exists()


@pytest.fixture
def topology():
    return {
        "nodes": [
            {"id": "lobby", "type": "main", "area": 46, "open_relation": "door"},
            {"id": "office", "type": "Entities", "area": 40, "open_relation": "open"},
            {"id": "restroom", "type": "Entities", "area": 10, "open_relation": "invalid"},
        ],
        "edges": [
            {"source": "lobby", "target": "office", "kind": "adjacent"},
            {"source": "lobby", "target": "restroom", "kind": "adjacent"},
        ],
    }


@pytest.fixture
def planning_files(tmp_path):
    program = {
        "reasoning": "office building",
        "vertical_connectivity": {"method": "stair", "cores": [
            {"type": "stair", "x": [0, 2], "y": [0, 2]},
        ]},
        "floors": [
            {"index": 1, "rooms": [{"id": "lobby"}, {"id": "office"}, {"id": "restroom"}]},
            {"index": 2, "copy": 1},
        ],
    }
    layout = {"nodes": {
        "main": {"polygon": [[2, 0], [10, 0], [10, 10], [0, 10], [0, 2], [2, 2]], "area": 96},
        "stair": {"polygon": [[0, 0], [2, 0], [2, 2], [0, 2]], "area": 4},
    }}
    (tmp_path / "program.json").write_text(json.dumps(program))
    (tmp_path / "layout.json").write_text(json.dumps(layout))
    Image.new("RGB", (1, 1)).save(tmp_path / "layout.png")
    return program, layout


def test_topology_copy_floor_and_original_postprocessing(tmp_path, planning_files, topology):
    calls = []
    def chat(messages, **kwargs):
        calls.append(messages)
        return json.dumps(topology)
    planner = TopologyBubblePlanner(str(tmp_path), workers=1, llm=SimpleNamespace(chat=chat))
    results = planner.plan_from_program(
        str(tmp_path / "program.json"), str(tmp_path / "layout.json"),
        img_floor1=str(tmp_path / "layout.png"), user_requirement="office with restrooms",
    )
    assert set(results) == {1, 2}
    assert len(calls) == 1
    assert calls[0][-1]["content"][1]["type"] == "image_url"
    assert "office with restrooms" in calls[0][-1]["content"][0]["text"]
    first = json.loads(Path(results[1]["json"]).read_text())
    second = json.loads(Path(results[2]["json"]).read_text())
    by_id = {node["id"]: node for node in first["nodes"]}
    assert by_id["lobby"]["area"] == 46
    assert by_id["lobby"]["open_relation"] == "open"
    assert by_id["office"]["open_relation"] == "open"
    assert by_id["restroom"]["open_relation"] == "door"
    assert by_id["stair"]["area"] == 4
    assert {"source": "stair", "target": "lobby", "kind": "access"} in first["edges"]
    assert second["meta"] == {"copied_from": 1, "floor": 2}
    assert second["nodes"] == first["nodes"] and second["edges"] == first["edges"]
    assert Path(results[1]["image"]).read_bytes() == Path(results[2]["image"]).read_bytes()


def test_topology_json_repair_and_invalid_response(tmp_path):
    client = SimpleNamespace(chat=lambda *args, **kwargs: 'preface {"nodes": [], "edges": [],} trailing')
    planner = TopologyBubblePlanner(str(tmp_path), llm=client)
    assert planner.ask_llm("plan") == {"nodes": [], "edges": []}
    client.chat = lambda *args, **kwargs: "not JSON"
    assert planner.ask_llm("plan") is None


@pytest.mark.parametrize("prefix,suffix", [
    ("", ""),
    ("```json\n", "\n```"),
    ("```\n", "\n```"),
    ("Final answer:\n```JSON\n", "\n```\nExplanation: {area} is unchanged."),
    ('Thinking {area}. ```json\n{"nodes": [], "edges": []}\n```\n</think>', ""),
    ('Thinking {area}. ```json\n{"nodes": [], "edges": []}\n```\n</think>```json\n', '\n```'),
    ('```json\n{"reasoning": "bad "quotes"}\n```json\n', '\n```'),
])
def test_topology_parses_final_json_after_reasoning(tmp_path, topology, prefix, suffix):
    raw = prefix + json.dumps(topology) + suffix
    planner = TopologyBubblePlanner(str(tmp_path), llm=SimpleNamespace(chat=lambda *a, **kw: raw))
    assert planner.ask_llm("plan") == topology
    assert (tmp_path / "topology_raw.txt").read_text() == raw


def test_topology_parses_last_json_block(tmp_path):
    initial = {"nodes": [{"id": "office", "type": "main", "area": 60}], "edges": []}
    final = {"nodes": [{"id": "office", "type": "main", "area": 177}], "edges": []}
    raw = ("Consider {area} and these alternatives:\n```json\n" + json.dumps(initial)
           + "\n```\nCorrection: use the measured area. Final answer:\n```json\n"
           + json.dumps(final) + "\n```")
    planner = TopologyBubblePlanner(str(tmp_path), llm=SimpleNamespace(chat=lambda *a, **kw: raw))
    assert planner.ask_llm("plan") == final
    assert (tmp_path / "topology_raw.txt").read_text() == raw


@pytest.mark.parametrize("raw", [
    "not JSON", "null", "[]", "42", "{}", '{"nodes": []}',
    '{"nodes": {}, "edges": []}', '{"nodes": [], "edges": null}',
    '{"nodes": [',
    '```json\n{"nodes": [], "edges": []}\n```\n</think>not JSON',
    '```json\n{"nodes": [], "edges": []}\n```\nFinal:\n```json\nnot JSON\n```',
])
def test_topology_rejects_invalid_json_and_graph_shape(tmp_path, raw):
    planner = TopologyBubblePlanner(str(tmp_path), llm=SimpleNamespace(chat=lambda *a, **kw: raw))
    assert planner.ask_llm("plan") is None


@pytest.mark.parametrize("completed_floor", [False, True])
def test_topology_parse_failure_does_not_repeat_requests(tmp_path, planning_files, topology, completed_floor):
    program, _ = planning_files
    if completed_floor:
        program["floors"].append({"index": 3, "rooms": []})
        (tmp_path / "program.json").write_text(json.dumps(program))
    calls = []

    def chat(messages, **kwargs):
        calls.append(messages)
        return json.dumps(topology) if completed_floor and len(calls) == 1 else "not JSON"

    planner = TopologyBubblePlanner(str(tmp_path), workers=1, llm=SimpleNamespace(chat=chat))
    failed_floor = 3 if completed_floor else 1
    with pytest.raises(RuntimeError, match=f"topology JSON for floor {failed_floor}"):
        planner.plan_from_program(str(tmp_path / "program.json"), str(tmp_path / "layout.json"))
    assert len(calls) == (2 if completed_floor else 1)


def test_area_wrapper_keeps_reference_area_allocation(tmp_path):
    topo = {
        "nodes": [
            {"id": "office", "type": "main", "area": 100},
            {"id": "zone", "type": "area", "area": 12},
            {"id": "meeting", "type": "Entities", "area": 24},
            {"id": "wet_zone", "type": "area", "area": 1},
            {"id": "restroom", "type": "Entities", "area": 12},
        ],
        "edges": [
            {"source": a, "target": b, "kind": "adjacent"}
            for a, b in [("office", "zone"), ("zone", "meeting"),
                         ("zone", "wet_zone"), ("wet_zone", "restroom")]
        ],
    }
    result = TopologyBubblePlanner(str(tmp_path))._enforce_area_rules(topo, gfa=177)
    areas = {n["id"]: n["area"] for n in result["nodes"]}
    assert areas == {"office": 141, "zone": 12, "meeting": 24, "wet_zone": 1, "restroom": 12}


def test_topology_invalid_copy_reference(tmp_path, planning_files, topology):
    program, _ = planning_files
    program["floors"][1]["copy"] = 9
    (tmp_path / "program.json").write_text(json.dumps(program))
    client = SimpleNamespace(chat=lambda *args, **kwargs: json.dumps(topology))
    planner = TopologyBubblePlanner(str(tmp_path), workers=1, llm=client)
    with pytest.raises(ValueError, match="Copy target floor 9"):
        planner.plan_from_program(str(tmp_path / "program.json"), str(tmp_path / "layout.json"))


def test_topology_prompt_matches_mansion(tmp_path, planning_files):
    root = Path(os.getenv("MANSION_REFERENCE_ROOT", str(Path(__file__).resolve().parents[2] / "MANSION")))
    source = root / "generation/topology_planner.py"
    if not source.exists():
        pytest.skip("MANSION reference checkout is not available")
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TopologyBubblePlanner")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_build_topology_prompt")
    for node in ast.walk(method):
        if isinstance(node, ast.ImportFrom) and node.module == "mansion.generation":
            node.module = "legoscene.planning"
    namespace = {"json": json, "Dict": dict, "Any": object, "Optional": Optional}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    planner = TopologyBubblePlanner(str(tmp_path), llm=SimpleNamespace(chat=lambda *args: ""))
    program, layout = planning_files
    args = (program, program["floors"][0], layout)
    assert planner._build_topology_prompt(*args) == namespace["_build_topology_prompt"](planner, *args)
    prompt_tree = ast.parse((root / "generation/prompts.py").read_text())
    original = next(n.value for n in prompt_tree.body if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "TOPOLOGY_PLANNER_TEMPLATE" for t in n.targets
    ))
    expected = ast.literal_eval(original)
    for before, after in (("Stairs and elevators", "Stairs"), ("elevator/stair", "stair"),
            ("elevator or stair", "stair"), ('type="elevator" / type="stair"', 'type="stair"'),
            ("main, Entities, area, elevator, stair", "main, Entities, area, stair"),
            ("stair/elevator", "stair"), ("elevator and stair", "stair"),
            ("main, elevator, and stair", "main and stair"),
            ("keep a 2m x 2m (area=4) core at the hinted bbox", "preserve the computed core bbox provided in the layout")):
        expected = expected.replace(before, after)
    assert prompts.TOPOLOGY_PLANNER_TEMPLATE == expected


@pytest.mark.parametrize("until", ["topology", "cuts"])
def test_graph_topology_and_cut_outputs(tmp_path, monkeypatch, planning_files, topology, until):
    program, _ = planning_files
    for name in ("PORTABLE_RUN_NAME", "PORTABLE_OUTLINE_POOL_DIR", "PORTABLE_OUTLINE_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PORTABLE_NO_TIMESTAMP", "1")
    monkeypatch.chdir(tmp_path)
    responses = iter([json.dumps(program), json.dumps({"room_materials": {}}), json.dumps(topology)])
    calls = []
    def chat(messages, **kwargs):
        calls.append(messages)
        return next(responses)
    monkeypatch.setattr(nodes, "OpenAIWrapper", lambda path: SimpleNamespace(chat=chat))
    state = run_pipeline(make_config("office", portable_outline_seed=42), until=until)
    assert len(calls) == 3
    assert set(state.portable["topology_jsons"]) == {1, 2}
    assert state.config.portable_topology_json_path == state.portable["topology_jsons"][1]
    if until == "cuts":
        assert set(state.portable["cut_plan_jsons"]) == {1, 2}
        plans = [json.loads(Path(path).read_text()) for path in state.portable["cut_plan_jsons"].values()]
        assert plans[0] == plans[1]
        assert plans[0]["rounds"][0]["children_room_ids"] == ["lobby", "office", "restroom"]
        assert state.portable["cut_plan_json"] == state.portable["cut_plan_jsons"][1]
    else:
        assert "cut_plan_jsons" not in state.portable
    assert not list(Path(state.portable["run_dir"]).glob("**/floorplan.json"))
