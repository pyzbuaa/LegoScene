"""Execute MANSION's original floor generator and solver against the migration."""

import ast
import copy
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from legoscene.scene.placement import (
    floor_objects, constraint_parser, placement_config, placement_strategies,
    geometry_utils, debug_utils, prompts,
)
from legoscene.scene.placement.pipeline import apply_floor

REFERENCE = Path(os.getenv("MANSION_REFERENCE_ROOT", str(Path(__file__).resolve().parents[2] / "MANSION")))


def original_tree(name):
    path = REFERENCE / "generation" / f"{name}.py"
    if not path.exists():
        pytest.skip("MANSION reference checkout is unavailable")
    return ast.parse(path.read_text())


class LocalImports(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if node.module and node.module.startswith("mansion.generation."):
            node.module = node.module.replace("mansion.generation.", "legoscene.scene.placement.")
        return node


@pytest.mark.parametrize("name,module", [
    ("placement_config", placement_config), ("constraint_parser", constraint_parser),
    ("placement_strategies", placement_strategies), ("geometry_utils", geometry_utils),
    ("debug_utils", debug_utils),
])
def test_supporting_algorithms_are_original(name, module):
    original = original_tree(name)
    actual = ast.parse(Path(module.__file__).read_text())
    # Only package imports change; all classes, functions and constants match.
    definitions = lambda tree: [ast.dump(n) for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    assert definitions(actual) == definitions(original)


def test_generator_and_solver_methods_are_original():
    original = LocalImports().visit(original_tree("floor_objects"))
    actual = ast.parse(Path(floor_objects.__file__).read_text())
    for node in ast.walk(actual):
        if isinstance(node, ast.ImportFrom) and node.level and node.module:
            node.module = "legoscene.scene.placement." + node.module
            node.level = 0
    for name in ("FloorObjectGenerator", "DFS_Solver_Floor"):
        methods = lambda tree: {n.name: n for cls in tree.body if isinstance(cls, ast.ClassDef) and cls.name == name
                                for n in cls.body if isinstance(n, ast.FunctionDef)}
        expected, migrated = methods(original), methods(actual)
        assert expected.keys() == migrated.keys()
        for method in expected:
            if name == "FloorObjectGenerator" and method == "__init__":
                continue  # Resource type annotation and equivalent string.format templates.
            if method == "remove_points":
                continue  # STRtree broad phase is executed against original R-tree below.
            if method == "generate_objects_per_room":
                for node in ast.walk(migrated[method]):
                    if hasattr(node, "body") and isinstance(node.body, list):
                        node.body = [n for n in node.body if not (
                            isinstance(n, ast.Assign) and len(n.targets) == 1
                            and ast.unparse(n.targets[0]) == "solver.debug_dir")]
                # ANSI terminal colors are optional; the message itself is unchanged.
                for node in ast.walk(expected[method]):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                        if node.args and ast.unparse(node.args[0]) == "Fore.RED + error_msg + Fore.RESET":
                            node.args[0] = ast.Name(id="error_msg", ctx=ast.Load())
            assert ast.dump(expected[method]) == ast.dump(migrated[method]), method


def test_floor_prompts_are_verbatim():
    for node in original_tree("prompts").body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if hasattr(prompts, name):
                assert getattr(prompts, name) == ast.literal_eval(node.value)


class LinearIndex:
    """Reference bounding-box query without requiring libspatialindex."""
    def __init__(self):
        self.bounds = {}

    def insert(self, key, bounds):
        self.bounds[key] = bounds

    def intersection(self, bounds):
        x1, y1, x2, y2 = bounds
        return [key for key, (a, b, c, d) in self.bounds.items()
                if a <= x2 and c >= x1 and b <= y2 and d >= y1]


def reference_classes():
    tree = LocalImports().visit(original_tree("floor_objects"))
    scope = dict(vars(floor_objects))
    scope["index"] = SimpleNamespace(Index=LinearIndex)
    scope["Fore"] = SimpleNamespace(RED="", RESET="")
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    # Constructor loading is replaced only at the resource boundary.
    for cls in classes:
        if cls.name == "FloorObjectGenerator":
            cls.body = [n for n in cls.body if not isinstance(n, ast.FunctionDef) or n.name != "__init__"]
            cls.bases = [ast.Attribute(value=ast.Name(id="floor_objects", ctx=ast.Load()),
                                       attr="FloorObjectGenerator", ctx=ast.Load())]
    scope["floor_objects"] = floor_objects
    exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])),
                 "original_floor_objects.py", "exec"), scope)
    return scope["FloorObjectGenerator"], scope["DFS_Solver_Floor"]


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


@pytest.mark.parametrize("names,plan,vertices", [
    (("desk-0",), "desk | edge", None),
    (("desk-0",), "desk | middle", None),
    (("desk-0", "chair-0"), "desk | edge\nchair | paired, desk", None),
    (("desk-0", "desk-1"), "desk | edge | matrix(rows=1, cols=2, h_gap=20, v_gap=20)", None),
    (("huge-0",), "huge | middle", None),
    (("desk-0",), "desk | edge", [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]]),
])
def test_real_solver_executes_reference(tmp_path, names, plan, vertices):
    original, _ = reference_classes()
    actual_requests, reference_requests = [], []
    def replay(requests):
        def llm(prompt):
            requests.append(prompt)
            return plan if len(requests) == 1 else "```json\n[]\n```"
        return llm
    actual = floor_objects.FloorObjectGenerator(SimpleNamespace(database=DATABASE), replay(actual_requests))
    expected = original(SimpleNamespace(database=DATABASE), replay(reference_requests))
    left, right = native_scene(tmp_path, names, vertices), native_scene(tmp_path, names, vertices)
    random.seed(42); np.random.seed(42)
    left_result = actual.generate_objects(left)
    random.seed(42); np.random.seed(42)
    right_result = expected.generate_objects(right)
    assert left_result == right_result
    assert actual_requests == reference_requests
    assert left.get("debug_parsed_constraints") == right.get("debug_parsed_constraints")
    assert left.get("raw_object_constraint_llm") == right.get("raw_object_constraint_llm")


@pytest.mark.parametrize("rows", [
    [{"object_name": "desk-0", "position": {"X": 9999, "Y": 9999}, "rotation": 37}],
    [{"object_name": "desk-0", "position": {"X": 100, "Y": 100}, "rotation": 90},
     {"object_name": "unknown", "position": {"X": 100, "Y": 100}, "rotation": 0}],
    [],
])
def test_baseline_retains_original_coordinates_rotations_and_partial_rows(tmp_path, rows):
    original, _ = reference_classes()
    reply = "```json\n" + json.dumps(rows) + "\n```"
    generators = [cls(SimpleNamespace(database=DATABASE), lambda prompt: reply)
                  for cls in (floor_objects.FloorObjectGenerator, original)]
    actual, expected = [g.generate_objects(native_scene(tmp_path), use_constraint=False) for g in generators]
    assert actual == expected
    if rows and rows[0]["position"]["X"] == 9999:
        assert actual[0]["position"]["x"] == 99.99
        assert actual[0]["rotation"]["y"] == 37
        selected = {"selected_objects": [{"roomId": "office", "object_name": "desk-0",
                      "dimensions_m": [.8, .6, .9], "assetId": "desk", "location": "floor"}]}
        adapted = apply_floor(selected, {"floor_objects": actual})
        assert len(adapted["floor_objects"]) == 1
        assert adapted["floor_objects"][0]["center_xy_m"] == [99.99, 99.99]
        assert adapted["floor_objects"][0]["yaw_deg"] == 323
        assert adapted["floor_objects"][0]["base_z_m"] == 0.
        assert actual[0]["position"]["y"] == .4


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


def test_baseline_malformed_fence_fails_like_reference(tmp_path):
    original, _ = reference_classes()
    for cls in (floor_objects.FloorObjectGenerator, original):
        generator = cls(SimpleNamespace(database=DATABASE), lambda prompt: "unfinished")
        with pytest.raises(IndexError):
            generator.generate_objects(native_scene(tmp_path), use_constraint=False)


def test_strtree_matches_original_bounds_and_covers_order():
    _, original = reference_classes()
    polygon = Polygon([(0, 0), (100, 0), (100, 30), (30, 30), (30, 100), (0, 100)])
    obstacles = {"desk": [None, 0, list(polygon.exterior.coords), 0], "debug_artifacts_dir": "/tmp"}
    points = [(x, y) for x in range(-10, 121, 10) for y in range(-10, 121, 10)]
    assert floor_objects.DFS_Solver_Floor(20).remove_points(points, obstacles) == original(20).remove_points(points, obstacles)


def test_rank_zero_fallback_is_retained(monkeypatch):
    _, original = reference_classes()
    for cls in (floor_objects.DFS_Solver_Floor, original):
        solver = cls(20)
        solver.current_room_id = "office"
        monkeypatch.setattr(solver, "_passes_reachability", lambda *a, **k: False)
        result = solver.get_solution(box(0, 0, 200, 200), [("desk-0", (80, 60), 3, 0, True)],
                                     {"desk-0": []}, {})
        assert result == solver.rank_solutions(solver.solutions)[0]
        assert solver.last_solution_score == solver._solution_score(result)


@pytest.mark.parametrize("x,z,expected", [(300, 400, 20), (600, 700, 35), (1100, 1200, 40)])
def test_original_grid_defaults(x, z, expected):
    config = placement_config.PlacementConfig()
    assert config.get_grid_size(x, z) == expected
    assert config.size_buffer == 10


def test_no_solution_uses_original_baseline_without_filtering(tmp_path, monkeypatch):
    original, original_solver = reference_classes()
    monkeypatch.setattr(floor_objects.DFS_Solver_Floor, "get_solution", lambda *args: None)
    monkeypatch.setattr(original_solver, "get_solution", lambda *args: None)
    requests = []
    def replay(prompt):
        requests.append(prompt)
        if len(requests) % 2:
            return "desk | edge"
        return '```json\n[{"object_name":"desk-0","position":{"X":9999,"Y":9999},"rotation":37}]\n```'
    actual = floor_objects.FloorObjectGenerator(SimpleNamespace(database=DATABASE), replay)
    expected = original(SimpleNamespace(database=DATABASE), replay)
    left = actual.generate_objects(native_scene(tmp_path))
    right = expected.generate_objects(native_scene(tmp_path))
    assert left == right
    assert left[0]["position"]["x"] == 99.99
    assert requests[:2] == requests[2:]


def test_fresh_graph_has_original_thirteen_node_prefix(tmp_path):
    from langgraph.graph import StateGraph
    from legoscene.pipeline.state import GraphState, PipelineState, Resources, make_config
    from legoscene.scene.architecture.pipeline import build_structure_graph
    from legoscene.scene.objects.pipeline import build_selection_graph
    from legoscene.scene.placement.pipeline import add_floor_node
    path = REFERENCE / "scripts/run_portable_full_pipeline.py"
    if not path.exists():
        pytest.skip("MANSION reference checkout is unavailable")
    fn = next(n for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == "_build_placement_graph")
    scope = {"StateGraph": StateGraph, "GraphState": GraphState, "PipelineConfig": object,
             "Dict": dict, "Any": object, "_wrap_node": lambda name: lambda state: state,
             "_wrap_prepare_floor_from_existing": lambda *args: lambda state: state,
             "_wrap_finalize_existing_floor": lambda *args: lambda state: state}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    expected = scope["_build_placement_graph"](object(), 1, {})
    state = PipelineState(make_config("office"), resources=Resources(llm=None))
    suffix = build_selection_graph(None, None, 1, tmp_path)
    name = add_floor_node(suffix, state, SimpleNamespace(database=DATABASE), 1, tmp_path)
    suffix.edges.discard(("refine_objects_1", "__end__"))
    suffix.add_edge("refine_objects_1", name)
    suffix.set_finish_point(name)
    actual = build_structure_graph(1, {}, tmp_path, suffix)
    assert list(actual.nodes) == list(expected.nodes)[:13]
    expected_edges = {edge for edge in expected.edges
                      if edge[0] in {*actual.nodes, "__start__"} and edge[1] in actual.nodes}
    assert actual.edges - {(name, "__end__")} == expected_edges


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
