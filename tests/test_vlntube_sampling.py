"""Executable parity checks for VLNTube relationship goals and candidate sampling."""

import ast
import copy
import random
from pathlib import Path

import numpy as np
import pytest

from legoscene.navigation import vlntube
from legoscene.navigation.goals import select_goals
from legoscene.navigation.sampling import SamplingConfig
from test_navigation_sampling import navigation, target, usd_inputs


REFERENCE = Path(__file__).resolve().parents[2] / "VLNTube"


def original_functions(relative, names):
    path = REFERENCE / relative
    if not path.exists():
        pytest.skip("VLNTube reference checkout is unavailable")
    tree = ast.parse(path.read_text())
    scope = dict(vars(vlntube))
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
    return scope


def test_bidirectional_relationship_selection_executes_original():
    graph = {
        "table_0/mesh": {"category": "table", "nearby_objects": {
            "chair_0/mesh": ["near", .1], "chair_1/mesh": ["near", .1], "lamp_0/mesh": ["on", .01]}},
        "chair_0/mesh": {"category": "chair", "nearby_objects": {"table_0/mesh": ["near", .1]}},
        "chair_1/mesh": {"category": "chair", "nearby_objects": {"table_0/mesh": ["near", .1]}},
        "lamp_0/mesh": {"category": "lamp", "nearby_objects": {"table_0/mesh": ["below", .01]}},
    }
    names = ["_is_relationship_unique", "find_bidirectionally_unique_objects_debug"]
    reference = original_functions("vistube/find_unique_objects.py", names)
    random.seed(1025)
    expected = reference[names[1]](copy.deepcopy(graph), 100000000)
    random.seed(1025)
    actual = vlntube.find_bidirectionally_unique_objects_debug(copy.deepcopy(graph), 100000000)
    assert actual == expected
    assert len(actual[1]["rel"] + actual[1]["sem"]) == 1


def test_largest_opposing_faces_execute_original():
    reference = original_functions("vistube/path_utils.py", ["get_opposing_faces_info"])
    for low, high in [([0, 0, 0], [2, 1, 1]), ([0, 0, 3], [1, 2, 4])]:
        actual = vlntube.get_opposing_faces_info(low, high)
        expected = reference["get_opposing_faces_info"](low, high)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a["center"], b["center"])
            np.testing.assert_array_equal(a["normal"], b["normal"])


def test_goal_selection_has_no_all_instances_fallback():
    targets = [{"instance_id": "/chair", "prim_path": "/chair", "room_id": "office", "category": "chair"}]
    graph = {"chair_0/mesh": {"category": "chair", "prim_path": "/chair", "nearby_objects": {}}}
    assert select_goals(targets, graph, 1025) == []


def test_candidate_defaults_match_vlntube():
    config = SamplingConfig()
    assert config.seed == 1025
    assert config.episodes_per_target == 5
    assert config.min_goal_distance_m == config.max_goal_distance_m == 1.5
    with pytest.raises(ValueError):
        SamplingConfig(episodes_per_target=6)


def test_surface_scene_graph_and_goals_bind_actual_usd_instances(usd_inputs):
    from pxr import UsdGeom
    from legoscene.navigation.goals import build_scene_graph
    from legoscene.navigation.sampling import collect_targets
    stage, scene, _ = usd_inputs
    plant = UsdGeom.Cube.Define(stage, "/World/Floor_1/Objects/main_plant_0")
    plant.CreateSizeAttr(.4)
    plant.AddTranslateOp().Set((3., 3., .2))
    scene["floor_objects"].append({"roomId": "main", "object_name": "plant-0", "assetId": "plant"})
    targets, _ = collect_targets(stage, scene)
    for item in targets:
        item["category"] = item["object_name"].split("-")[0]
    graph = build_scene_graph(stage, targets)
    assert sum(len(n["nearby_objects"]) for n in graph.values()) == 2
    goals = select_goals(targets, graph, 1025)
    assert len(goals) == 1  # Reverse descriptions do not duplicate a relationship task.
    goal = goals[0]
    assert goal["relational_goal"]["relation"] == "near"
    assert stage.GetPrimAtPath(goal["prim_path"])
    assert stage.GetPrimAtPath(goal["relational_goal"]["reference_id"])
    assert select_goals(targets, graph, 1025) == goals


def test_unknown_categories_are_filtered_without_inventing_object_labels():
    targets = [{"instance_id": "/a", "prim_path": "/a", "room_id": "office", "category": "unknown"},
               {"instance_id": "/b", "prim_path": "/b", "room_id": "office", "category": "desk"}]
    graph = {"unknown_0/a": {"category": "unknown", "prim_path": "/a", "room": "office",
                             "nearby_objects": {"desk_1/b": ["near", .1]}},
             "desk_1/b": {"category": "desk", "prim_path": "/b", "room": "office",
                          "nearby_objects": {"unknown_0/a": ["near", .1]}}}
    assert select_goals(targets, graph, 1025) == []


def test_representatives_are_reproducible_and_remain_on_free_room_cells():
    from legoscene.navigation.candidates import representative_starts
    from shapely.geometry import Point, Polygon
    occupancy = np.ones((30, 40), dtype=np.uint8)
    occupancy[8:22, 8:12] = 0
    rooms = [{"id": "a", "vertices": [[0, 0], [2, 0], [2, 3], [0, 3]]},
             {"id": "b", "vertices": [[2, 0], [4, 0], [4, 3], [2, 3]]}]
    nav = {"occupancy": occupancy, "metadata": {"origin_xy_m": [0, 0], "resolution_m": .1},
           "scene": {"rooms": rooms}}
    starts = representative_starts(nav)
    assert starts == representative_starts(nav)
    assert 2 <= len(starts) <= 10
    for row, col in starts:
        assert occupancy[row, col]
        assert any(Polygon(r["vertices"]).covers(Point((col + .5) * .1, (row + .5) * .1)) for r in rooms)


def test_one_requested_path_still_uses_source_51_attempt_budget(navigation, target, monkeypatch):
    from legoscene.navigation import sampling
    from test_action_planner import GeometryQueries
    from shapely.geometry import box
    calls = []
    monkeypatch.setattr(sampling, "representative_starts", lambda nav: [(i // 10, i % 10) for i in range(70)])
    def failed(*args):
        calls.append(args)
        return {"status": "no_path", "expansions": 1}
    monkeypatch.setattr(sampling, "plan_actions", failed)
    result = sampling.sample_tasks(navigation, [target], SamplingConfig(episodes_per_target=1),
                                   GeometryQueries(box(-5, -5, 5, 5)))
    assert len(calls) == result["report"]["target_results"][0]["attempts"] == 51
    assert not result["episodes"]


def test_same_instance_with_different_relational_goals_gets_distinct_episodes(navigation, target):
    from legoscene.navigation.sampling import sample_tasks
    from test_action_planner import GeometryQueries
    from shapely.geometry import box
    other = {**target, "goal_id": "goal_box_on_another_reference",
             "relational_goal": {**target["relational_goal"], "reference_id": "/another_reference"}}
    result = sample_tasks(navigation, [target, other], SamplingConfig(episodes_per_target=1, min_path_m=1),
                          GeometryQueries(box(-5, -5, 5, 5), box(-.4, -.4, .4, .4)))
    assert len(result["episodes"]) == 2
    assert len({e["episode_id"] for e in result["episodes"]}) == 2
    assert {e["relational_goal"]["reference_id"] for e in result["episodes"]} == {"/reference", "/another_reference"}
