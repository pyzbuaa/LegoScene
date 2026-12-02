"""Compare the floorplan stage with executable MANSION reference code."""

import ast
import copy
import importlib
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


REFERENCE = Path(os.getenv("MANSION_REFERENCE_ROOT", str(Path(__file__).resolve().parents[2] / "MANSION")))
MODULES = [
    ("legoscene.layout.outline", "generation/outline_generator.py"),
    ("legoscene.planning.program", "generation/building_program.py"),
    ("legoscene.planning.cores", "generation/core_validator.py"),
    ("legoscene.planning.topology", "generation/topology_planner.py"),
    ("legoscene.planning.cutting", "pipeline/nodes/portable_cutting.py"),
    ("legoscene.planning.seed_specs", "generation/llm_seed_guidance.py"),
    ("legoscene.planning.seeds", "generation/seed_guidance.py"),
    ("legoscene.layout.grid", "generation/procthor_adapter.py"),
    ("legoscene.layout.seed_energy", "generation/seed_energy.py"),
    ("legoscene.layout.seed_expand", "generation/llm_seed_expand.py"),
    ("legoscene.layout.floorplan", "pipeline/nodes/portable_convert.py"),
    ("legoscene.pipeline.geometry", "pipeline/nodes/portable_llm_growth.py"),
    ("legoscene.pipeline.geometry", "pipeline/utils/portable_helpers.py"),
    ("legoscene.pipeline.geometry", "scripts/run_portable_full_pipeline.py"),
    ("legoscene.pipeline.nodes", "pipeline/nodes/portable_setup.py"),
    ("legoscene.pipeline.nodes", "pipeline/nodes/portable_topology.py"),
    ("legoscene.pipeline.nodes", "pipeline/nodes/portable_cutting.py"),
]


def reference_tree(relative):
    path = REFERENCE / relative
    if not path.is_file():
        pytest.skip("MANSION reference checkout is not available")
    return ast.parse(path.read_text())


class NormalizeAdapters(ast.NodeTransformer):
    """Ignore import locations, documentation and observational progress logging."""

    def visit_ImportFrom(self, node):
        node.module = (node.module or "").rsplit(".", 1)[-1]
        node.level = 0
        if any(alias.name == "prompts" for alias in node.names):
            node.module = "planning"
        if node.module in {"generation", "planning"}:
            node.module = "planning"
        if node.module in {"openai_wrapper", "llm"}:
            node.module = "llm"
        if node.module == "outline_generator":
            node.module = "outline"
        return node

    def visit_Import(self, node):
        if all(alias.name == "re" for alias in node.names):
            return None
        return node

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "OpenAIWrapper":
            node.keywords = [kw for kw in node.keywords if kw.arg != "node_name"]
        if isinstance(node.func, ast.Name) and node.func.id == "generate_seed_plan_bbox":
            for kw in node.keywords:
                if kw.arg == "llm":
                    kw.value = ast.Constant(None)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "submit" and node.args:
            first = node.args[0]
            if (isinstance(first, ast.Attribute) and first.attr == "run" and isinstance(first.value, ast.Call)
                    and isinstance(first.value.func, ast.Name) and first.value.func.id == "copy_context"):
                node.args = node.args[1:]
        return self.generic_visit(node)

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id in {"message", "print"}:
            return None
        return self.generic_visit(node)

    def visit_With(self, node):
        if all(isinstance(item.context_expr, ast.Call) and isinstance(item.context_expr.func, ast.Name)
               and item.context_expr.func.id == "step" for item in node.items):
            return [child for stmt in node.body if (child := self.visit(stmt)) is not None]
        return self.generic_visit(node)


def definitions(tree):
    return {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


@pytest.mark.parametrize("module_name,relative", MODULES)
def test_floorplan_algorithms_match_reference(module_name, relative):
    module = importlib.import_module(module_name)
    actual = definitions(ast.parse(Path(module.__file__).read_text()))
    expected = definitions(reference_tree(relative))
    for name in actual.keys() & expected.keys():
        if module_name.endswith("nodes") and name == "portable_validate_cores":
            continue  # Physical stair dimensions and one-metre core raster alignment.
        if module_name.endswith("cores") and name in {"validate_cores", "run", "to_layout_nodes", "visualize_layout"}:
            continue  # Deliberate stair-only sizing/placement policy, tested in test_cores/test_stairs.
        if module_name.endswith("program") and name == "BuildingProgramPlanner":
            for tree in (actual[name], expected[name]):
                tree.body = [n for n in tree.body if not isinstance(n, ast.FunctionDef) or n.name != "_build_prompt"]
        left = NormalizeAdapters().visit(copy.deepcopy(actual[name]))
        right = NormalizeAdapters().visit(copy.deepcopy(expected[name]))
        assert ast.dump(left) == ast.dump(right), f"{module_name}.{name} differs from {relative}"


def test_floorplan_graph_structure_matches_reference():
    from legoscene.pipeline import graph
    actual = definitions(ast.parse(Path(graph.__file__).read_text()))["_build_floorplan_graph"]
    expected = definitions(reference_tree("scripts/run_portable_full_pipeline.py"))["_build_floorplan_graph"]
    assert ast.dump(actual) == ast.dump(expected)


def reference_namespace(relative, module, names=None):
    tree = reference_tree(relative)
    selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                and (node.name in names if names is not None else hasattr(module, node.name))]

    class RedirectImports(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if node.module == "mansion.generation":
                node.module = "legoscene.planning"
            if node.module == "mansion.generation.outline_generator":
                node.module = "legoscene.layout.outline"
            return node

    tree = RedirectImports().visit(ast.Module(body=selected, type_ignores=[]))
    namespace = dict(vars(module))
    exec(compile(tree, str(REFERENCE / relative), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("floors", [1, 2, 4])
@pytest.mark.parametrize("raw", ['{"floors": []}', 'not JSON', '```json\n{"floors": []}\n```'])
def test_program_requests_and_retries_match_reference(tmp_path, floors, raw):
    from legoscene.planning import program
    original = reference_namespace("generation/building_program.py", program)["BuildingProgramPlanner"]
    original._build_prompt = program.BuildingProgramPlanner._build_prompt
    calls = []

    def chat(messages, **kwargs):
        calls.append((copy.deepcopy(messages), kwargs))
        return raw

    def run(cls):
        planner = cls(str(tmp_path), llm=SimpleNamespace(chat=chat))
        planner.layout = {"nodes": {"main": {"area": 120}}, "total_area": 120}
        result = planner.ask_llm("office", floors, None)
        files = {path.name: path.read_text() for path in tmp_path.glob("*")}
        for path in tmp_path.glob("*"):
            path.unlink()
        saved = copy.deepcopy(calls)
        calls.clear()
        return result, files, saved

    assert run(program.BuildingProgramPlanner) == run(original)


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_small_parent_growth_matches_reference(seed):
    from legoscene.layout import seed_expand
    original = reference_namespace("generation/llm_seed_expand.py", seed_expand)
    kwargs = dict(boundary=[[0, 0], [6, 0], [6, 2], [0, 2]], room_specs=[
        {"id": 0, "name": "counter", "seed": [5, 1], "area_ratio": .9},
        {"id": 1, "name": "preparation", "seed": [1, 1], "area_ratio": .1}],
        grid_size=2, trials=8, max_retries=3, clean_all_spurs=True,
        topology_constraints={"adjacency_pairs": [["counter", "preparation"]]})
    random.seed(seed)
    np.random.seed(seed)
    expected = original["search_best_growth"](**copy.deepcopy(kwargs))
    random.seed(seed)
    np.random.seed(seed)
    assert seed_expand.search_best_growth(**copy.deepcopy(kwargs)) == expected


def floorplan_reference(llm):
    """Load the original stage graph and algorithms without simulator bootstrap."""
    from langgraph.graph import StateGraph
    from legoscene.pipeline import geometry, nodes
    from legoscene.pipeline.graph import GraphState
    from legoscene.planning import cores, cutting, program, seeds, topology
    from legoscene.layout import floorplan, seed_expand

    reference_nodes = dict(vars(nodes))
    for relative in ("pipeline/nodes/portable_setup.py", "pipeline/nodes/portable_setup_run_from_data.py",
                     "pipeline/nodes/portable_topology.py", "pipeline/nodes/portable_cutting.py"):
        namespace = reference_namespace(relative, nodes)
        for name in definitions(reference_tree(relative)):
            if hasattr(nodes, name):
                reference_nodes[name] = namespace[name]
    cut = reference_namespace("pipeline/nodes/portable_cutting.py", cutting)["_build_cut_sequence_from_topology"]
    reference_nodes["portable_plan_cut_sequence"].__globals__["_build_cut_sequence_from_topology"] = cut
    reference_nodes["BuildingProgramPlanner"] = reference_namespace(
        "generation/building_program.py", program)["BuildingProgramPlanner"]
    reference_nodes["TopologyBubblePlanner"] = reference_namespace(
        "generation/topology_planner.py", topology)["TopologyBubblePlanner"]
    # Compare unchanged MANSION growth/copy behavior under the new explicit
    # stair policy; core fitting itself is checked independently.
    reference_nodes["validate_run"] = cores.run
    reference_nodes["BuildingProgramPlanner"]._build_prompt = program.BuildingProgramPlanner._build_prompt
    # Functions execute in the namespace in which they were compiled.
    for name in ("portable_building_program", "portable_fill_materials", "portable_validate_cores",
                 "portable_generate_topology"):
        reference_nodes[name].__globals__.update({key: reference_nodes[key] for key in
            ("BuildingProgramPlanner", "TopologyBubblePlanner", "validate_run")})

    original_validate = reference_nodes["portable_validate_cores"]
    def validate_stairs(state):
        result = original_validate(state)
        result.portable["preferred_grid_size"] = 1.0
        return result
    reference_nodes["portable_validate_cores"] = validate_stairs
    reference_nodes["portable_program_and_cores"].__globals__["portable_validate_cores"] = validate_stairs

    reference_seed = reference_namespace("generation/seed_guidance.py", seeds)
    reference_seed["OpenAIWrapper"] = lambda **kwargs: llm
    reference_geometry = reference_namespace("pipeline/nodes/portable_llm_growth.py", geometry)
    reference_geometry["generate_seed_plan_bbox"] = reference_seed["generate_seed_plan_bbox"]
    reference_geometry["search_best_growth"] = reference_namespace(
        "generation/llm_seed_expand.py", seed_expand)["search_best_growth"]
    reference_script = reference_namespace("scripts/run_portable_full_pipeline.py", geometry, names={
        "_redirect_layout_with_types", "_wrap_prepare_floor", "_wrap_finalize_floor",
        "_wrap_finalize_copy_floor", "_wrap_floor_router", "_wrap_passthrough",
        "_wrap_set_global_env_profile", "_build_floorplan_graph"})
    reference_script.update(StateGraph=StateGraph, GraphState=GraphState, random=random,
                            time=SimpleNamespace(time=lambda: 1700000042))
    actions = {name: reference_nodes[name] for name in (
        "portable_setup_run_from_data", "portable_generate_outline", "portable_program_and_cores",
        "portable_generate_topology", "portable_plan_cut_sequence_per_floor")}

    def bootstrap(state):
        state.resources.llm = llm
        return state

    actions.update(bootstrap_resources=bootstrap,
                   portable_llm_growth=reference_geometry["portable_llm_growth"],
                   portable_build_floorplan=reference_namespace(
                       "pipeline/nodes/portable_convert.py", floorplan)["portable_build_floorplan"])
    reference_script["_wrap_node"] = lambda name: lambda state: {"pipeline": actions[name](state["pipeline"])}
    return reference_script["_build_floorplan_graph"]


@pytest.mark.parametrize("case", ["single", "copy", "independent", "multiround", "invalid_seed", "empty_rounds"])
def test_complete_floorplan_graph_matches_reference(tmp_path, monkeypatch, case):
    from legoscene.pipeline import nodes
    from legoscene.pipeline import graph as graph_module
    from legoscene.pipeline.graph import run_pipeline
    from legoscene.pipeline.state import PipelineState, make_config
    from test_geometry import seed_response

    for name in ("PORTABLE_RUN_NAME", "PORTABLE_OUTLINE_POOL_DIR", "PORTABLE_OUTLINE_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PORTABLE_NO_TIMESTAMP", "1")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(nodes, "time", SimpleNamespace(time=lambda: 1700000042))
    floors = 1 if case in {"single", "invalid_seed", "empty_rounds"} else 3
    boundary = [[0, 0], [12, 0], [12, 12], [0, 12]]
    outline = tmp_path / "outline.json"
    outline.write_text(json.dumps({"polygon": boundary}))
    rooms = [{"id": "hub"}, {"id": "office"}, {"id": "meeting"}]
    program = {"floor_height_m": 2.7, "vertical_connectivity": {"method": "stair", "cores": [
        {"type": "stair", "x": [0, 2], "y": [0, 2]}]},
        "floors": [{"index": 1, "rooms": rooms}]}
    if floors > 1:
        program["floors"] += ([{"index": 2, "copy": 1}, {"index": 3, "copy": 2}]
            if case == "copy" else [{"index": 2, "rooms": rooms}, {"index": 3, "copy": 2}])
    topo = {"nodes": [{"id": "hub", "type": "main", "area": 52},
                      {"id": "zone", "type": "area", "area": 88},
                      {"id": "office", "type": "Entities", "area": 44},
                      {"id": "meeting", "type": "Entities", "area": 44},
                      {"id": "stair_1", "type": "stair", "area": 4}],
            "edges": [{"source": a, "target": b, "kind": "adjacent"} for a, b in
                      [("hub", "zone"), ("hub", "stair_1"), ("zone", "office"), ("zone", "meeting")]]}
    if case == "empty_rounds":
        topo = {"nodes": [topo["nodes"][0], topo["nodes"][-1]], "edges": [topo["edges"][1]]}
    base_count = sum("copy" not in floor for floor in program["floors"])
    responses = [json.dumps(program), '{"default_floor_material": "oak", "default_wall_material": "paint"}']
    responses += [json.dumps(topo)] * base_count
    if case != "empty_rounds":
        responses += (["[]", "[]"] if case == "invalid_seed" else [seed_response(1), seed_response(2)]) * base_count

    def run(label, reference):
        calls = []
        pending = iter(responses)

        def chat(messages, **kwargs):
            calls.append((copy.deepcopy(messages), kwargs))
            return next(pending)

        llm = SimpleNamespace(chat=chat)
        cfg = make_config("office", floors=floors, area=144, output_dir=str(tmp_path / label),
                          portable_outline_json_path=str(outline), portable_topology_workers=1,
                          seed_growth_trials=8, seed_growth_max_retries=1)
        np.random.seed(42)
        state = PipelineState(cfg)
        error = None
        try:
            if reference:
                graph = floorplan_reference(llm)(cfg).compile()
                state = graph.invoke({"pipeline": state}, config={"recursion_limit": 1000})["pipeline"]
            else:
                monkeypatch.setattr(nodes, "OpenAIWrapper", lambda path: llm)
                monkeypatch.setattr(graph_module, "PipelineState", lambda config: state)
                state = run_pipeline(cfg)
        except (ValueError, RuntimeError) as exc:
            error = (type(exc).__name__, str(exc))
        root = tmp_path / label
        files = {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}

        def normalize(value):
            return json.loads(json.dumps(value).replace(str(root / "office/temp"), "<output>/office")
                              .replace(str(root), "<output>"))

        def contents(name, content):
            return normalize(json.loads(content)) if name.endswith(".json") else content.replace(
                str(root / "office/temp").encode(), b"<output>/office").replace(str(root).encode(), b"<output>")

        if reference:
            data = {name: contents(name, content) for name, content in files.items()}
            published = {}
        else:
            data = {name.replace("office/temp/", "office/", 1): contents(name, content)
                    for name, content in files.items() if name.startswith("office/temp/")}
            published = {name: contents(name, content) for name, content in files.items()
                         if not name.startswith("office/temp/")}
            data.update({name: content for name, content in published.items() if name.endswith(".png")})
        return normalize(state.portable), normalize(calls), data, normalize(error), published

    expected, expected_calls, expected_files, expected_error, _ = run("expected", True)
    actual, actual_calls, actual_files, actual_error, published = run("actual", False)
    assert actual_error == expected_error
    assert actual_calls == expected_calls
    assert actual_files.keys() == expected_files.keys()
    for name in actual_files:
        assert actual_files[name] == expected_files[name], name
    for key, value in expected.items():
        if key == "per_floor_results" and expected_error is None:
            value = copy.deepcopy(value)
            for index, info in value.items():
                info["floorplan_json"] = f"<output>/office/floor_{index}/floorplan.json"
        assert actual[key] == value, key
    required = {}
    if expected_error is None:
        required = {name: content for name, content in expected_files.items() if name.endswith(".png")}
        required["office/building_program.json"] = expected_files["office/building_program.json"]
        for index, info in expected["per_floor_results"].items():
            required[f"office/floor_{index}/floorplan.json"] = expected_files[
                info["floorplan_json"].replace("<output>/", "")]
    assert published == required
