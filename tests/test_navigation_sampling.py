import json
import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError
from shapely.geometry import box

from legoscene.assets.artvip import file_hash
from legoscene.navigation.config import NavigationConfig
from legoscene.navigation.paths import compute_goal_distances, restore_path, sample_starts, validate_graph
from legoscene.navigation.sampling import (
    SamplingConfig, cell_positions, collect_targets, goal_viewpoints, load_sampling_inputs, sample_tasks,
    save_tasks,
)
from test_action_planner import GeometryQueries, assert_action_alignment


def open_graph(rows, columns):
    occupancy = np.ones((rows, columns), dtype=np.uint8)
    edges = np.zeros((rows, columns, 2), dtype=bool)
    edges[:, :-1, 0] = True
    edges[:-1, :, 1] = True
    return occupancy, edges


def test_shortest_path_respects_barrier_instead_of_euclidean_distance():
    occupancy, edges = open_graph(5, 5)
    edges[:4, 1, 0] = False
    distances, next_cells = compute_goal_distances(occupancy, edges, [(0, 3)])
    path = restore_path((0, 1), distances, next_cells)
    assert distances[0, 1] == 10 and len(path) == 11
    assert path[0] == (0, 1) and path[-1] == (0, 3)
    assert (4, 1) in path and (4, 2) in path
    for (row, col), (y, x) in zip(path, path[1:]):
        assert edges[min(row, y), min(col, x), 0 if row == y else 1]


def test_multisource_bfs_selects_nearest_goal_and_handles_disconnected_region():
    occupancy, edges = open_graph(3, 7)
    edges[:, 4, 0] = False
    distances, next_cells = compute_goal_distances(occupancy, edges, [(0, 0), (0, 4), (0, 0)])
    assert restore_path((2, 3), distances, next_cells)[-1] == (0, 4)
    assert distances[2, 6] == -1
    with pytest.raises(ValueError, match="cannot reach"):
        restore_path((2, 6), distances, next_cells)
    next_cells[2, 3] = (2, 3)
    with pytest.raises(ValueError, match="next-cell"):
        restore_path((2, 3), distances, next_cells)


@pytest.mark.parametrize("damage", ["outside", "blocked_edge", "shape", "dtype", "occupancy"])
def test_invalid_graphs_are_rejected(damage):
    occupancy, edges = open_graph(3, 3)
    if damage == "outside":
        edges[0, -1, 0] = True
    elif damage == "blocked_edge":
        occupancy[0, 0] = 0
    elif damage == "shape":
        edges = edges[:, :, :1]
    elif damage == "dtype":
        edges = edges.astype(np.uint8)
    else:
        occupancy[0, 0] = 2
    with pytest.raises(ValueError):
        validate_graph(occupancy, edges)


@pytest.mark.parametrize("goals", [[], [(-1, 0)], [(3, 0)], [(1, 1)]])
def test_invalid_goals_are_rejected(goals):
    occupancy, edges = open_graph(3, 3)
    occupancy[1, 1] = 0
    edges[1, 0, 0] = edges[1, 1, 0] = edges[0, 1, 1] = edges[1, 1, 1] = False
    with pytest.raises(ValueError):
        compute_goal_distances(occupancy, edges, goals)


@pytest.mark.parametrize("fields", [
    {"min_path_m": 4, "max_path_m": 3}, {"min_goal_distance_m": 2, "max_goal_distance_m": 1},
    {"episodes_per_target": 0}, {"max_episodes": 0}, {"max_goal_viewpoints": 0}, {"max_path_m": float("nan")},
    {"start_separation_m": -1}, {"target_ids": ["a", "a"]}, {"unknown": True},
])
def test_sampling_config_rejects_invalid_inputs(fields):
    with pytest.raises(ValidationError):
        SamplingConfig(**fields)


def test_start_sampling_is_reproducible_spaced_and_uses_graph_distance():
    distances = np.arange(100).reshape(10, 10)
    config = SimpleNamespace(episodes_per_target=5, min_path_m=3, max_path_m=5, start_separation_m=.2)
    a = sample_starts(distances, .1, config, np.random.default_rng(42))
    assert a == sample_starts(distances, .1, config, np.random.default_rng(42))
    assert len(a) == 5
    assert all(3 <= distances[cell] * .1 <= 5 for cell in a)
    assert all(np.linalg.norm(np.subtract(x, y)) * .1 >= .2 - 1e-8 for i, x in enumerate(a) for y in a[i + 1:])


@pytest.fixture
def navigation(monkeypatch):
    # Isolate action/acceptance tests from the separately tested KMedoids stage.
    monkeypatch.setattr("legoscene.navigation.sampling.representative_starts",
                        lambda navigation: [(1, 1), (1, 8), (8, 1), (8, 8), (4, 1)])
    occupancy, edges = open_graph(10, 10)
    return {"occupancy": occupancy, "edges": edges,
            "metadata": {"origin_xy_m": [-5, -5], "resolution_m": 1, "elevation_m": 3,
                         "floor_index": 2, "config_sha256": "agent", "config": {"agent": {"id": "dog"}}},
            "scene": {"rooms": [{"id": "main", "vertices": [[-5, -5], [5, -5], [5, 5], [-5, 5]]}]},
            "input_sha256": {"map": "checksum"}}


@pytest.fixture
def target():
    return {"instance_id": "/World/Floor_2/Procedural/box", "prim_path": "/World/Floor_2/Procedural/box",
            "room_id": "main", "bbox_min_m": [-.4, -.4, 3], "bbox_max_m": [.4, .4, 3.5],
            "goal_id": "goal_box_near_table", "relational_goal": {
                "target_id": "/World/Floor_2/Procedural/box", "reference_id": "/reference",
                "relation": "near", "reverse_relation": "near", "reference_category": "table"}}


def test_goal_candidates_are_outside_target_inside_room_and_not_marked_visible(navigation, target):
    views = goal_viewpoints(target, navigation["scene"]["rooms"][0], navigation,
                           SamplingConfig(), np.random.default_rng(42))
    assert views
    for view in views:
        x, y, z = view["position_m"]
        assert z == 3 and (abs(x) > .4 or abs(y) > .4)
        # The camera faces the chosen largest side face, as in VLNTube.
        face_x = -.4 if x < 0 else .4
        assert view["yaw_rad"] == pytest.approx(math.atan2(-y, face_x - x))
        assert not view["visibility_verified"]
    assert cell_positions([(0, 0), (9, 9)], navigation["metadata"]).tolist() == [[-4.5, -4.5], [4.5, 4.5]]


def test_complete_action_tasks_are_reproducible_and_checked(navigation, target):
    config = SamplingConfig(episodes_per_target=2, min_path_m=3, max_path_m=6)
    queries = GeometryQueries(box(-5, -5, 5, 5), box(-.4, -.4, .4, .4))
    a = sample_tasks(navigation, [target], config, queries)
    assert a == sample_tasks(navigation, [target], config, queries)
    assert a["report"]["status"] == "complete" and len(a["episodes"]) == 2
    assert a["report"]["schema_version"] == "legoscene.navigation_tasks.v2"
    assert len({e["episode_id"] for e in a["episodes"]}) == 2
    for episode in a["episodes"]:
        path = episode["reference_path"]
        assert math.dist(path[-1][:2], episode["requested_goal_viewpoint"]["position_m"][:2]) <= config.planner.goal_tolerance_m + 1e-8
        assert 3 <= episode["reference_distance_m"] <= 6
        assert episode["start_position_m"] == episode["reference_path"][0]
        assert episode["goal_position_m"] == episode["reference_path"][-1]
        assert all(p[2] == 3 for p in episode["reference_path"])
        assert -math.pi <= episode["start_yaw_rad"] <= math.pi
        assert episode["data_status"] == "geometry_only" and episode["continuous_motion_verified"]
        assert not episode["visibility_verified"] and not episode["robot_traversal_verified"]
        plan = {"status": "success", "states": [[s[0], s[1], s[3]] for s in episode["reference_states"]],
                "actions": episode["actions"], "distance_m": episode["reference_distance_m"]}
        assert_action_alignment(plan, config.planner, queries)
    changed = sample_tasks(navigation, [target], config.model_copy(update={"seed": 43}), queries)
    assert a["episodes"] != changed["episodes"]


@pytest.mark.parametrize("limit", [2, 4])
def test_total_episode_limit_preserves_real_complete_paths(navigation, target, limit):
    config = SamplingConfig(episodes_per_target=3, max_episodes=limit, min_path_m=3, max_path_m=6)
    other = {**target, "instance_id": target["instance_id"]+"_other", "prim_path": target["prim_path"]+"_other",
             "goal_id": "goal_other"}
    queries = GeometryQueries(box(-5, -5, 5, 5), box(-.4, -.4, .4, .4))
    result = sample_tasks(navigation, [target, other], config, queries)
    assert len(result["episodes"]) == result["report"]["requested_episodes"] == limit
    assert result["report"]["status"] == "complete"
    assert all(row["reason"] == "accepted" for row in result["report"]["target_results"])
    for episode in result["episodes"]:
        assert len(episode["reference_states"]) == len(episode["actions"])+1
        assert episode["continuous_motion_verified"]


def test_sampling_filters_hidden_views_and_checks_actual_endpoints(navigation, target):
    config = SamplingConfig(episodes_per_target=2, min_path_m=3, max_path_m=6)
    queries = GeometryQueries(box(-5, -5, 5, 5), box(-.4, -.4, .4, .4))
    checked = []

    def visible(item, state):
        assert item["instance_id"] == target["instance_id"]
        assert state[2] == 3
        checked.append(state)
        return state[0] < -.75

    result = sample_tasks(navigation, [target], config, queries, goal_visible=visible)
    assert result["report"]["status"] == "complete"
    assert result["report"]["visibility_verified"]
    for episode in result["episodes"]:
        assert episode["visibility_verified"] and episode["data_status"] == "goal_visible"
        assert episode["reference_states"][-1] in checked
        assert visible(target, episode["reference_states"][-1])
    assert all(view["position_m"][0] < -.75 and view["visibility_verified"]
               for view in result["targets"][0]["goal_viewpoints"])


def test_sampling_rejects_visibility_lost_between_candidate_and_actual_stop(navigation, target):
    config = SamplingConfig(episodes_per_target=1, min_path_m=3, max_path_m=6)
    queries = GeometryQueries(box(-5, -5, 5, 5), box(-.4, -.4, .4, .4))

    def visible(item, state):
        # Candidate grid centers are visible; the continuous action endpoint can differ.
        return all(abs(value * 2 - round(value * 2)) < 1e-10 for value in state[:2])

    result = sample_tasks(navigation, [target], config, queries, goal_visible=visible)
    assert not result["episodes"]
    assert result["report"]["target_results"][0]["planning_failures"]["goal_not_visible"] > 0


def test_sampling_reports_targets_with_no_visible_goals(navigation, target):
    result = sample_tasks(navigation, [target], SamplingConfig(),
                          GeometryQueries(box(-5, -5, 5, 5)), goal_visible=lambda item, state: False)
    assert not result["episodes"]
    assert result["report"]["target_results"][0]["reason"] == "no_visible_goal_viewpoints"


def test_missing_goals_and_insufficient_starts_are_reported(navigation, target):
    config = SamplingConfig(min_path_m=100, max_path_m=200)
    queries = GeometryQueries(box(-5, -5, 5, 5))
    result = sample_tasks(navigation, [target], config, queries)
    assert result["report"]["status"] == "empty"
    assert result["report"]["target_results"][0]["reason"] == "insufficient_valid_action_paths"
    target["bbox_min_m"] = [100, 100, 3]
    target["bbox_max_m"] = [101, 101, 4]
    result = sample_tasks(navigation, [target], config, queries)
    assert result["report"]["target_results"][0]["reason"] == "no_goal_viewpoints"
    with pytest.raises(ValueError, match="Unknown target"):
        sample_tasks(navigation, [target], SamplingConfig(target_ids=["typo"]), queries)


@pytest.fixture
def usd_inputs(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, Tf

    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    path = "/World/Floor_1/Objects/" + Tf.MakeValidIdentifier("main_desk-0")
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set((2, 3, 0))
    shape = UsdGeom.Cube.Define(stage, path + "/Body")
    shape.CreateSizeAttr(1)
    shape.AddTranslateOp().Set((0, 0, .5))
    stage.GetRootLayer().Save()
    scene = {"floor_index": 1, "elevation_m": 0,
             "rooms": [{"id": "main", "vertices": [[0, 0], [10, 0], [10, 10], [0, 10]]}],
             "floor_objects": [{"object_name": "desk-0", "roomId": "main", "assetId": "asset"}],
             "selected_objects": [{"object_name": "not_placed"}]}
    (tmp_path / "scene.json").write_text(json.dumps(scene))
    occupancy, edges = open_graph(10, 10)
    np.save(tmp_path / "occupancy.npy", occupancy)
    np.save(tmp_path / "edges.npy", edges)
    config = NavigationConfig.model_validate({"agent": {"id": "dog", "collision_proxy": {"radius_m": .2, "height_m": .3}},
                                               "navigation": {"resolution_m": 1}})
    metadata = {"schema_version": "legoscene.navigation.v1", "config": config.model_dump(), "config_sha256": config.identity(),
                "collision_queries_verified": True, "origin_xy_m": [0, 0], "elevation_m": 0,
                "resolution_m": 1, "shape": [10, 10], "edge_axes": ["+X", "+Y"], "floor_index": 1,
                "scene_json": str(tmp_path / "scene.json"), "scene_json_sha256": file_hash(tmp_path / "scene.json"),
                "scene_usd": str(tmp_path / "scene.usda"), "usd_layer_sha256": {str(tmp_path / "scene.usda"): file_hash(tmp_path / "scene.usda")}}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    return stage, scene, tmp_path


def test_targets_use_usd_world_bounds_and_actual_instances(usd_inputs):
    from pxr import UsdGeom

    stage, scene, _ = usd_inputs
    targets, rejected = collect_targets(stage, scene)
    assert not rejected and len(targets) == 1
    assert targets[0]["bbox_min_m"] == [1.5, 2.5, 0]
    assert targets[0]["bbox_max_m"] == [2.5, 3.5, 1]
    UsdGeom.Imageable(stage.GetPrimAtPath(targets[0]["prim_path"])).MakeInvisible()
    assert collect_targets(stage, scene)[1][0]["reason"] == "hidden_target"


@pytest.mark.parametrize("damage", ["scene", "usd", "config", "shape", "convention"])
def test_stale_or_inconsistent_maps_are_rejected(usd_inputs, damage):
    _, _, directory = usd_inputs
    assert load_sampling_inputs(directory)["occupancy"].shape == (10, 10)
    if damage in {"scene", "usd"}:
        path = directory / ("scene.json" if damage == "scene" else "scene.usda")
        path.write_text(path.read_text() + "\n")
    else:
        path = directory / "metadata.json"
        metadata = json.loads(path.read_text())
        if damage == "config":
            metadata["config"]["agent"]["collision_proxy"]["height_m"] = .8
        elif damage == "shape":
            metadata["shape"] = [20, 5]
        else:
            metadata["edge_axes"] = ["+Y", "+X"]
        path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        load_sampling_inputs(directory)


def test_action_task_files_and_cli_refuses_overwrite_before_runtime(usd_inputs):
    stage, scene, directory = usd_inputs
    config_path = directory / "sampling.json"
    config_path.write_text(SamplingConfig(episodes_per_target=1, min_path_m=.25).model_dump_json())
    output = directory / "tasks"
    navigation = load_sampling_inputs(directory)
    targets, _ = collect_targets(stage, scene)
    # This test exercises an already selected task; scene-graph selection is tested separately.
    targets[0].update(goal_id="goal_desk_near_reference", relational_goal={
        "target_id": targets[0]["instance_id"], "reference_id": "/reference", "relation": "near"})
    queries = GeometryQueries(box(0, 0, 10, 10), box(1.5, 2.5, 2.5, 3.5))
    config = SamplingConfig(episodes_per_target=1, min_path_m=.25)
    result = sample_tasks(navigation, targets, config, queries)
    output.mkdir()
    save_tasks(result, navigation, output)
    command = [sys.executable, "scripts/sample_navigation.py", "--navigation", str(directory),
               "--config", str(config_path), "--output", str(output)]
    episodes = [json.loads(line) for line in (output / "episodes.jsonl").read_text().splitlines()]
    assert len(episodes) == 1
    assert (output / "preview.png").stat().st_size > 0
    assert json.loads((output / "sampling_report.json").read_text())["status"] == "complete"
    before = (output / "episodes.jsonl").read_bytes()
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert (output / "episodes.jsonl").read_bytes() == before
