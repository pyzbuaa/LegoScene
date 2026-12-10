"""Structure regressions and executable comparison with the MANSION checkout."""

import ast
import copy
import importlib
import json
import os
from pathlib import Path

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


REFERENCE = Path(os.getenv("MANSION_REFERENCE_ROOT", str(Path(__file__).resolve().parents[2] / "MANSION")))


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


def reference_definitions(relative, module):
    """Load original algorithms without importing its simulator/CLIP dependencies."""
    path = REFERENCE / relative
    if not path.exists():
        pytest.skip("MANSION reference checkout is not available")
    tree = ast.parse(path.read_text())
    definitions = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    namespace = dict(vars(module))
    code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                            *definitions], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(path), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("module_name,reference_path,names", [
    ("topology", "pipeline/nodes/portable_floorplan_topology.py",
     ["_as_polygon", "_shared_edge_length", "_edge_kind", "build_topology_from_floorplan", "portable_topology_from_floorplan"]),
    ("rooms", "pipeline/nodes/portable_convert.py",
     ["_room_type_from_name", "_to_3d_floor_polygon", "_segment_to_points", "_point2_from_any", "_segment_key",
      "_edge_direction", "_wall_polygon_3d", "portable_compress_geometry", "generatewalls", "_compute_adjacency"]),
    ("context", "pipeline/nodes/portable_segment.py", ["portable_load_segment_context"]),
    ("doors", "generation/doors.py", ["_room_key", "parse_door_plan", "get_connection", "get_connection_exterior",
                                     "get_room_pairs_str", "get_room_size_str", "get_room_size"]),
    ("windows", "generation/windows.py", ["_room_key", "parse_raw_plan", "get_wall_for_windows"]),
    ("walls", "generation/walls.py", ["update_walls", "create_rectangles"]),
    ("resources", "core/mansion.py", ["empty_house", "_resolve_room_name", "_merge_open_pairs", "_existing_open_pairs",
                                     "generate_doors", "generate_windows"]),
])
def test_migrated_algorithms_are_verbatim(module_name, reference_path, names):
    module = importlib.import_module("legoscene.scene.architecture." + module_name)
    path = REFERENCE / reference_path
    if not path.exists():
        pytest.skip("MANSION reference checkout is not available")
    reference_tree = ast.parse(path.read_text())
    actual_tree = ast.parse(Path(module.__file__).read_text())
    def definitions(tree):
        return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    expected, actual = definitions(reference_tree), definitions(actual_tree)
    for name in names:
        assert ast.dump(actual[name], include_attributes=False) == ast.dump(expected[name], include_attributes=False), name


@pytest.mark.parametrize("shared", [.3, .5, .9, 1., 2.])
def test_topology_threshold_and_wall_faces_match_reference(shared):
    from legoscene.scene.architecture import topology, rooms, resources
    floorplan = {"boundary": {"polygon": [[0, 0], [2, 0], [2, shared], [1, shared], [1, 2], [0, 2]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [1, 0], [1, 2], [0, 2]]},
                  {"id": "office", "type": "office", "polygon": [[1, 0], [2, 0], [2, shared], [1, shared]]}],
        "edges": [{"source": "main", "target": "office", "kind": "adjacent"}]}
    reference = reference_definitions("pipeline/nodes/portable_floorplan_topology.py", topology)
    original = {"nodes": floorplan["nodes"], "edges": floorplan["edges"]}
    actual = topology.build_topology_from_floorplan(floorplan, original)
    assert actual == reference["build_topology_from_floorplan"](floorplan, original)
    assert bool(actual["edges"]) == (shared >= .5)


def test_structure_graph_matches_reference_prefix(tmp_path):
    from legoscene.scene.architecture.pipeline import build_structure_graph
    path = REFERENCE / "scripts/run_portable_full_pipeline.py"
    if not path.exists():
        pytest.skip("MANSION reference checkout is not available")
    tree = ast.parse(path.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_build_placement_graph")
    # Execute the original graph builder with inert wrappers: topology is compared
    # independently of runtime dependencies and the later furnishing nodes.
    from langgraph.graph import StateGraph
    from legoscene.pipeline.state import GraphState
    namespace = {"StateGraph": StateGraph, "GraphState": GraphState, "PipelineConfig": object,
                 "Dict": dict, "Any": object,
                 "_wrap_node": lambda name: lambda state: state,
                 "_wrap_prepare_floor_from_existing": lambda *args: lambda state: state,
                 "_wrap_finalize_existing_floor": lambda *args: lambda state: state}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    reference = namespace["_build_placement_graph"](object(), 1, {})
    actual = build_structure_graph(1, {}, tmp_path)
    assert list(actual.nodes) == list(reference.nodes)[:10]
    assert actual.edges - {("generate_windows_1", "__end__")} == {
        edge for edge in reference.edges if edge[0] in {*actual.nodes, "__start__"} and edge[1] in actual.nodes}


@pytest.mark.parametrize("relations", [("door", "door"), ("open", "open")])
def test_rooms_compression_and_walls_execute_reference(tmp_path, relations):
    from legoscene.scene.architecture import rooms
    from legoscene.scene.architecture.resources import Architecture
    plan = {"boundary": {"polygon": [[0, 0], [8, 0], [8, 4], [0, 4]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [2, 0], [4, 0], [4, 4], [0, 4]],
                   "open_relation": relations[0]},
                  {"id": "office", "type": "office", "polygon": [[4, 0], [8, 0], [8, 4], [4, 4]],
                   "open_relation": relations[1]}],
        "edges": [{"source": "main", "target": "office", "kind": "adjacent"}]}
    local = structure_state(tmp_path, plan, ReplayLLM())
    local.resources.mansion = Architecture(lambda prompt: "")
    local.portable.update(floorplan_json=local.portable["floorplan_jsons"][1], current_floor=1, floor_height=3.2)
    original = copy.deepcopy(local)
    reference = reference_definitions("pipeline/nodes/portable_convert.py", rooms)
    # The only room adaptation is the absence of a local material database.
    reference["_fallback_floor_material"] = reference["_fallback_wall_material"] = lambda room: None
    for name in ("generaterooms", "portable_compress_geometry", "generatewalls"):
        getattr(rooms, name)(local)
        reference[name](original)
        assert local.scene == original.scene
    paired = [wall for wall in local.scene["walls"] if wall["connected_rooms"]]
    assert len(paired) == (2 if relations == ("door", "door") else 0)


@pytest.mark.parametrize("door_plan", [
    None,
    "main | office | doorway | double | oak",
    "main | office | doorframe | single | N/A",
    "main | office | open | N/A | N/A",
    "bad output",
    "invented | office | doorway | single | oak",
])
def test_door_prompt_normalization_and_recovery_execute_reference(tmp_path, door_plan):
    from legoscene.scene.architecture import doors, rooms
    from legoscene.scene.architecture.resources import Architecture
    plan = {"boundary": {"polygon": [[0, 0], [8, 0], [8, 4], [0, 4]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]},
                  {"id": "office", "type": "office", "polygon": [[4, 0], [8, 0], [8, 4], [4, 4]]}],
        "edges": [{"source": "main", "target": "office", "kind": "adjacent"}]}
    state = structure_state(tmp_path, plan, ReplayLLM())
    state.resources.mansion = Architecture(lambda prompt: "")
    state.portable.update(floorplan_json=state.portable["floorplan_jsons"][1], current_floor=1)
    rooms.generaterooms(state)
    rooms.generatewalls(state)
    state.scene["original_floorplan"] = plan
    actual_prompts, expected_prompts, selections = [], [], []
    actual = doors.DoorGenerator(lambda prompt: actual_prompts.append(prompt) or door_plan)
    reference_cls = reference_definitions("generation/doors.py", doors)["DoorGenerator"]
    reference = reference_cls.__new__(reference_cls)
    reference.json_template = copy.deepcopy(actual.json_template)
    reference._debug = False
    reference.doorway_template = actual.doorway_template
    reference.llm = lambda prompt: expected_prompts.append(prompt) or door_plan
    # Asset handling is replaced only at the reference's asset boundary. The
    # original planner, parsers, graph repair and fallback still execute.
    reference.door_data = {"fixture": {"boundingBox": {"x": 1., "y": 2.}, "type": "doorway"}}
    reference.select_door = lambda kind, size, style, **kw: selections.append((kind, size, style)) or "fixture"
    reference.get_random_door = lambda width: "fixture"
    reference.get_door_polygon = lambda segment, *args, **kwargs: ([], {}, [], segment)
    left = actual.generate_doors(copy.deepcopy(state.scene), "N/A")
    right = reference.generate_doors(copy.deepcopy(state.scene), "N/A")
    assert actual_prompts == expected_prompts
    assert (left[0], left[2:]) == (right[0], right[2:])
    assert [{key: d[key] for key in actual.json_template if key != "assetId"} for d in left[1]] == [
        {key: d[key] for key in actual.json_template if key != "assetId"} for d in right[1]]
    if selections:
        # Ordinary door widths deliberately differ from MANSION's free choice.
        assert [(kind, style) for kind, size, style in selections] == [
            (d["connection_type"], d["style"]) for d in left[1] if d["connection_type"] is not None]
        assert all(d["size"] == "single" for d in left[1] if d["connection_type"] is not None)


@pytest.mark.parametrize("plan", [
    "main | north | fixed | (150, 120) | 2 | 90",
    "1. main | NORTH | HUNG | (87, 160) | 1 | 50.\nmain | south | slider | (120, 91) | 2 | 60",
    "main | east | slider | (120, 120) | 1 | 90\nunknown | north | fixed | (150, 120) | 1 | 90",
    "invalid\nmain | north | fixed | (150, 120) | invalid | 90",
])
def test_window_prompt_parse_and_wall_selection_execute_reference(tmp_path, plan):
    from legoscene.scene.architecture import windows, rooms
    from legoscene.scene.architecture.resources import Architecture
    floorplan = {"boundary": {"polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]},
        "nodes": [{"id": "main", "type": "main", "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]}], "edges": []}
    state = structure_state(tmp_path, floorplan, ReplayLLM())
    state.resources.mansion = Architecture(lambda prompt: "")
    state.portable.update(floorplan_json=state.portable["floorplan_jsons"][1], current_floor=1)
    rooms.generaterooms(state)
    rooms.generatewalls(state)
    # Reserve the east wall as a door, just as the source window planner does.
    east = next(w for w in state.scene["walls"] if w.get("connect_exterior") and w["direction"] == "east")
    state.scene["doors"] = [{"wall0": east["id"], "wall1": east["connect_exterior"]}]
    actual_prompts, expected_prompts, selected = [], [], []
    actual = windows.WindowGenerator(lambda prompt: actual_prompts.append(prompt) or plan)
    reference_cls = reference_definitions("generation/windows.py", windows)["WindowGenerator"]
    reference = reference_cls.__new__(reference_cls)
    reference.json_template = copy.deepcopy(actual.json_template)
    reference.window_template = actual.window_template
    reference.llm = lambda prompt: expected_prompts.append(prompt) or plan
    reference.select_window = lambda kind, size: selected.append((kind, size)) or "fixture"
    reference.get_window_polygon = lambda wid, height, quantity, wall, walls: (
        [[]], [{}], [[]], [[]], [wall["id"]], walls)
    left = actual.generate_windows(copy.deepcopy(state.scene), "N/A")
    right = reference.generate_windows(copy.deepcopy(state.scene), "N/A")
    assert actual_prompts == expected_prompts
    assert left[0:2] == right[0:2]
    assert [{k: w[k] for k in ("room0", "room1", "roomId", "wall0", "wall1")} for w in left[2]] == [
        {k: w[k] for k in ("room0", "room1", "roomId", "wall0", "wall1")} for w in right[2]]
    assert selected == [(w["window_type"], w["window_size"]) for w in left[2]]
    assert all(w["wall0"] != east["id"] for w in left[2])


def test_rebuilt_topology_routes_missing_links_with_reference_bfs():
    from legoscene.scene.architecture import topology
    floorplan = {"boundary": {"polygon": [[0, 0], [6, 0], [6, 2], [0, 2]]},
        "nodes": [{"id": rid, "type": "main" if rid == "main" else "office",
                   "polygon": [[i*2, 0], [(i+1)*2, 0], [(i+1)*2, 2], [i*2, 2]]}
                  for i, rid in enumerate(("main", "hall", "office"))]}
    original = {"nodes": floorplan["nodes"], "edges": [{"source": "main", "target": "office"}]}
    reference = reference_definitions("pipeline/nodes/portable_floorplan_topology.py", topology)
    actual = topology.build_topology_from_floorplan(floorplan, original)
    assert actual == reference["build_topology_from_floorplan"](floorplan, original)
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
