import ast
import copy
import json
import os
from pathlib import Path

import pytest

from legoscene.planning import prompts
from legoscene.planning.program import BuildingProgramPlanner
from legoscene.pipeline import nodes
from legoscene.pipeline.graph import run_pipeline
from legoscene.pipeline.state import make_config
from test_floorplan_parity import reference_namespace


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append((copy.deepcopy(messages), kwargs))
        return next(self.responses)


@pytest.fixture
def program():
    return {
        "reasoning": "small office",
        "vertical_connectivity": {
            "method": "stair",
            "cores": [{"type": "stair", "x": [0, 2], "y": [0, 2]}],
        },
        "floors": [
            {"index": 1, "rooms": [{"id": "lobby"}, {"id": "office"}]},
            {"index": 2, "copy": 1},
        ],
    }


def test_program_parsing_retry_and_default_height(tmp_path, program):
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps({"nodes": {"main": {
        "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]], "area": 100,
    }}, "total_area": 100}))
    llm = ScriptedLLM(["not JSON", "```json\n" + json.dumps(program) + "\n```"])
    planner = BuildingProgramPlanner(str(tmp_path), llm=llm)
    result = planner.run(
        str(layout), "", floors=2, requirement="office", include_materials=False,
        output_basename="building_program_nomaterials",
    )
    assert result["floor_height_m"] == 2.7
    assert result["floors"] == program["floors"]
    assert len(llm.calls) == 2
    assert all("json_mode" not in kwargs for _, kwargs in llm.calls)
    assert "Return only a single strict JSON object" in llm.calls[1][0][-1]["content"][0]["text"]
    assert (tmp_path / "building_program_nomaterials_raw_retry.txt").exists()
    assert json.loads((tmp_path / "building_program_nomaterials.json").read_text()) == result


@pytest.mark.parametrize("invalid", [
    {"reasoning": "unfinished", "copy": 1},
    {"floors": [], "vertical_connectivity": {"cores": []}},
    {"floors": [{"index": 1, "rooms": []}, {"index": 2, "copy": 1}], "vertical_connectivity": {"cores": []}},
])
def test_program_keeps_reference_schema_tolerance(tmp_path, program, invalid):
    llm = ScriptedLLM([json.dumps(invalid), json.dumps(program)])
    planner = BuildingProgramPlanner(str(tmp_path), llm=llm)
    planner.layout = {"nodes": {"main": {"area": 100}}}
    assert planner.ask_llm("office", 2, None) == invalid
    assert len(llm.calls) == 1


@pytest.mark.parametrize("floors", [1, 2, 4])
def test_program_prompt_matches_reference_for_every_floor_count(tmp_path, floors):
    from legoscene.planning import program
    original = reference_namespace("generation/building_program.py", program)["BuildingProgramPlanner"]
    planner = BuildingProgramPlanner(str(tmp_path), llm=ScriptedLLM([]))
    expected = original(str(tmp_path), llm=ScriptedLLM([]))
    planner.layout = {"nodes": {"main": {"area": 120}}}
    expected.layout = planner.layout
    old_rule = "If floors < 4 and the user does not explicitly request an elevator, prefer stair-only vertical connectivity; otherwise choose appropriately."
    new_rule = "Use stair-only vertical connectivity. Do not plan elevators. Multi-floor buildings require a stair core."
    assert planner._build_prompt("office", floors, False) == expected._build_prompt("office", floors, False).replace(old_rule,new_rule)


@pytest.mark.parametrize("core_type", ["stair", "elevator"])
def test_single_floor_does_not_add_core_rejection(tmp_path, program, core_type):
    invalid = copy.deepcopy(program)
    invalid["floors"] = invalid["floors"][:1]
    invalid["vertical_connectivity"] = {
        "method": core_type, "cores": [{"type": core_type, "x": [0, 2], "y": [0, 2]}]}
    valid = copy.deepcopy(invalid)
    valid["vertical_connectivity"] = {"method": "none", "cores": []}
    llm = ScriptedLLM([json.dumps(invalid), json.dumps(valid)])
    planner = BuildingProgramPlanner(str(tmp_path), llm=llm)
    planner.layout = {"nodes": {"main": {"area": 120}}}
    assert planner.ask_llm("single-story office", 1, None) == invalid
    assert len(llm.calls) == 1


@pytest.mark.parametrize("material_map", [
    {"lobby": {"floor_material": "stone"}},
    [{"room_id": "lobby", "floor_material": "stone"}],
])
def test_material_merge_preserves_program_and_floor_copies(tmp_path, program, material_map):
    original = copy.deepcopy(program)
    planner = BuildingProgramPlanner(str(tmp_path), llm=ScriptedLLM([]))
    result = planner._apply_materials(program, {
        "default_floor_material": "oak", "default_wall_material": "white paint",
        "room_materials": material_map,
    })
    assert program == original
    assert result["floors"][1] == {"index": 2, "copy": 1}
    assert result["floors"][0]["rooms"][0]["floor_material"] == "stone"
    assert result["floors"][0]["rooms"][1]["floor_material"] == "oak"
    assert result["floors"][0]["rooms"][0]["wall_material"] == "white paint"
    assert result["vertical_connectivity"] == original["vertical_connectivity"]


def test_invalid_response_stops_planning(tmp_path):
    planner = BuildingProgramPlanner(str(tmp_path), llm=ScriptedLLM(["invalid", "invalid"]))
    assert planner._chat_and_parse([], "invalid_program") is None
    assert not (tmp_path / "invalid_program.json").exists()


@pytest.mark.parametrize("prefix,suffix", [
    ('```json\n{"reasoning": "unfinished thought with "quotes"</think>', ''),
    ('Reasoning {area}. Example:\n```json\n{"floors": []}\n```\nFinal:\n```json\n', '\n```'),
    ('```json\n{"reasoning": "bad "quotes"}\n```json\n', '\n```'),
])
def test_program_keeps_reference_failure_on_multiple_json_blocks(tmp_path, program, prefix, suffix):
    raw = prefix + json.dumps(program) + suffix
    llm = ScriptedLLM([raw, raw])
    planner = BuildingProgramPlanner(str(tmp_path), llm=llm)
    assert planner._chat_and_parse([], "program") is None
    assert len(llm.calls) == 2
    assert (tmp_path / "program_raw.txt").read_text() == raw


def test_planning_templates_match_mansion():
    root = Path(os.getenv(
        "MANSION_REFERENCE_ROOT", str(Path(__file__).resolve().parents[2] / "MANSION")
    ))
    path = root / "generation/prompts.py"
    if not path.exists():
        pytest.skip("MANSION reference checkout is not available")
    names = {"MATERIAL_PLANNER_TEMPLATE"}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    assert getattr(prompts, target.id) == ast.literal_eval(node.value).replace("Stair/elevator", "Stair")
    assert "size exactly 2x2" not in prompts.BUILDING_PROGRAM_TEMPLATE
    assert "none | stair" in prompts.BUILDING_PROGRAM_TEMPLATE
    assert not hasattr(prompts,"CORE_REPAIR_TEMPLATE")


def test_graph_program_materials_and_cores(tmp_path, monkeypatch, program):
    for name in ("PORTABLE_OUTLINE_POOL_DIR", "PORTABLE_OUTLINE_KEY", "PORTABLE_RUN_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PORTABLE_NO_TIMESTAMP", "1")
    monkeypatch.chdir(tmp_path)
    llm = ScriptedLLM([json.dumps(program), json.dumps({
        "default_floor_material": "oak", "default_wall_material": "white paint",
        "room_materials": {},
    })])
    monkeypatch.setattr(nodes, "OpenAIWrapper", lambda path: llm)
    cfg = make_config("office", floors=2, area=200, portable_outline_seed=42)
    state = run_pipeline(cfg, until="program")
    run_dir = Path(state.portable["run_dir"])
    final_program = json.loads(Path(state.portable["program_json"]).read_text())
    layout = json.loads((run_dir / "floor_polygon.json").read_text())
    assert len(llm.calls) == 2
    assert llm.calls[0][0][-1]["content"][1]["type"] == "image_url"
    assert final_program["floors"][0]["rooms"][0]["floor_material"] == "oak"
    assert final_program["floors"][1] == {"index": 2, "copy": 1}
    assert layout["boundary"]["polygon"] == [[0, 0], [16, 0], [16, 12], [0, 12]]
    assert "stair" in layout["nodes"]
    assert state.portable["floor_height"] == 2.7
    assert state.config.portable_program_json_path == str(run_dir.parent / "building_program.json")
    assert (run_dir / "building_program_materials_plan.json").exists()
    assert Path(state.portable["layout_png"]).is_file()


def test_program_failure_does_not_call_materials_or_cores(tmp_path, monkeypatch):
    monkeypatch.setenv("PORTABLE_NO_TIMESTAMP", "1")
    monkeypatch.delenv("PORTABLE_OUTLINE_POOL_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    llm = ScriptedLLM(["invalid", "invalid"])
    monkeypatch.setattr(nodes, "OpenAIWrapper", lambda path: llm)
    cfg = make_config("office", output_dir=str(tmp_path), portable_outline_seed=42)
    with pytest.raises(RuntimeError, match="Building program generation failed"):
        run_pipeline(cfg, until="program")
    assert len(llm.calls) == 2
    assert not (tmp_path / "office/building_program.json").exists()
