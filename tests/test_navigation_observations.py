import copy
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from pydantic import ValidationError

from legoscene.navigation.config import CameraConfig, ObservationConfig, load_navigation_config
from legoscene.navigation.action_planner import ActionPlannerConfig
from legoscene.navigation.observations import camera_pose, goal_visibility, load_observation_inputs, normalize_depth, validate_episode
from legoscene.navigation.sampling import load_sampling_inputs
from legoscene.scene.common import save_json
from test_navigation_sampling import usd_inputs


@pytest.mark.parametrize("ready_after", [5, None])
def test_camera_buffers_wait_for_readiness_and_stop_at_deadline(monkeypatch, ready_after):
    from types import SimpleNamespace
    from legoscene.navigation import observations

    calls = []
    empty = np.array([])
    rgb = np.zeros((2, 2, 4), dtype=np.uint8)
    depth = np.ones((2, 2), dtype=np.float32)
    segmentation = {"data": np.ones((2, 2), dtype=np.uint32)}

    def read(value, unavailable):
        return value if ready_after and len(calls) >= ready_after else unavailable

    annotators = {
        "rgb": SimpleNamespace(get_data=lambda **kwargs: read(rgb, empty)),
        "distance_to_image_plane": SimpleNamespace(get_data=lambda **kwargs: read(depth, empty)),
        "instance_id_segmentation": SimpleNamespace(get_data=lambda **kwargs: read(segmentation, {"data": empty})),
    }
    monkeypatch.setattr(observations.time, "sleep", lambda seconds: None)
    if ready_after is None:
        ticks = iter([0, 601])
        monkeypatch.setattr(observations.time, "monotonic", lambda: next(ticks))
    buffers = observations._capture_buffers(annotators, lambda **kwargs: calls.append(kwargs))
    assert len(calls) == (ready_after or 1)
    assert buffers["rgb"].size == (rgb.size if ready_after else 0)
    assert all(call == {"delta_time": 0, "rt_subframes": 8, "pause_timeline": True} for call in calls)


def test_observation_config_is_independent_of_geometry_identity():
    geometry = load_navigation_config("config/navigation.example.json")
    before = geometry.identity()
    observation = ObservationConfig.model_validate_json(Path("config/navigation.observation.example.json").read_text())
    changed = observation.model_copy(update={"camera": observation.camera.model_copy(update={"offset_m": (0, 0, .2)})})
    assert before == geometry.identity()
    assert observation.agent_id == geometry.agent.id
    assert observation.identity() != changed.identity()


def test_default_observation_configuration_identity_survives_json_roundtrip():
    config = ObservationConfig(agent_id="dog", camera={"offset_m": [0, 0, .25]})
    assert config.identity() == ObservationConfig.model_validate_json(config.model_dump_json()).identity()


@pytest.mark.parametrize("fields", [
    {"offset_m": [0, 0]}, {"offset_m": [0, 0, float("nan")]}, {"rotation_rpy_deg": [0, float("inf"), 0]},
    {"resolution": [0, 224]}, {"resolution": [224.5, 224]}, {"resolution": [True, 224]},
    {"horizontal_fov_deg": 0}, {"horizontal_fov_deg": 180}, {"horizontal_fov_deg": float("nan")},
    {"clipping_range_m": [1, 1]}, {"clipping_range_m": [2, 1]}, {"clipping_range_m": [0, 20]}, {"typo": True},
])
def test_invalid_camera_configs_are_rejected(fields):
    with pytest.raises(ValidationError):
        CameraConfig.model_validate({"offset_m": [0, 0, .25], **fields})


@pytest.mark.parametrize("fields", [{"goal_min_visible_pixels": 0}, {"goal_min_visible_pixels": 1.2},
                                   {"goal_min_visible_pixels": 60000}, {"agent_id": ""}])
def test_invalid_observation_configs_are_rejected(fields):
    with pytest.raises(ValidationError):
        ObservationConfig.model_validate({"agent_id": "dog", "camera": {"offset_m": [0, 0, .25]}, **fields})


@pytest.mark.parametrize("yaw,position,forward", [
    (0, [1.15, 2, 3.25], [1, 0, 0]),
    (math.pi / 2, [1, 2.15, 3.25], [0, 1, 0]),
    (math.pi, [.85, 2, 3.25], [-1, 0, 0]),
])
def test_camera_mount_offset_and_view_follow_body_rotation(yaw, position, forward):
    config = CameraConfig(offset_m=(.15, 0, .25))
    p, f, up = camera_pose([1, 2, 3, yaw], config)
    assert p == pytest.approx(position)
    assert f == pytest.approx(forward, abs=1e-12)
    assert up == pytest.approx([0, 0, 1])


def test_mount_pitch_and_roll_rotate_the_view_without_rotating_installation_offset():
    config = CameraConfig(offset_m=(.15, 0, .25), rotation_rpy_deg=(0, 30, 0))
    position, forward, up = camera_pose([0, 0, 0, 0], config)
    assert position == pytest.approx([.15, 0, .25])
    assert forward == pytest.approx([math.sqrt(3) / 2, 0, -.5])
    assert up == pytest.approx([.5, 0, math.sqrt(3) / 2])
    _, forward, up = camera_pose([0, 0, 0, 0], config.model_copy(update={"rotation_rpy_deg": (90, 0, 0)}))
    assert forward == pytest.approx([1, 0, 0])
    assert up == pytest.approx([0, -1, 0], abs=1e-12)


def test_depth_preserves_meters_and_marks_invalid_values_zero():
    config = CameraConfig(offset_m=(0, 0, .25), resolution=(4, 2), clipping_range_m=(.01, 20))
    data = np.array([[1.25, 10, np.nan, np.inf], [-1, .005, 20.01, 20]])
    expected = np.array([[1.25, 10, 0, 0], [0, 0, 0, 20]], dtype=np.float32)
    assert np.array_equal(normalize_depth(data, config), expected)
    assert np.array_equal(normalize_depth(data[:, :, None], config), expected)
    assert normalize_depth(data, config).dtype == np.float32
    with pytest.raises(ValueError, match="depth buffer"):
        normalize_depth(data.T, config)


def test_visibility_matches_target_and_descendants_without_prefix_confusion():
    segmentation = {"data": np.array([[1, 2, 3], [1, 0, 4]], dtype=np.uint32),
                    "info": {"idToLabels": {"1": "/World/Target/Leg", "2": "/World/Target/Top",
                                             "3": "/World/TargetOther", "4": "/World/Other"}}}
    result, mask = goal_visibility(segmentation, "/World/Target", (3, 2), 3)
    assert result["checked"] and result["target_visible"]
    assert result["visible_pixels"] == 3 and result["image_fraction"] == .5
    assert np.array_equal(mask, [[True, True, False], [True, False, False]])
    assert not goal_visibility(segmentation, "/World/Target", (3, 2), 4)[0]["target_visible"]
    absent, _ = goal_visibility(segmentation, "/World/Hidden", (3, 2), 1)
    assert absent["checked"] and not absent["target_visible"] and absent["visible_pixels"] == 0
    with pytest.raises(ValueError):
        goal_visibility({"data": segmentation["data"], "info": {}}, "/World/Target", (3, 2), 1)


@pytest.fixture
def episode():
    return {"episode_id": "nav_test", "floor_index": 2, "agent_config_sha256": "agent",
            "reference_states": [[1, 2, 3, 0], [1, 2, 3, math.pi / 12],
                                 [1 + .25 * math.cos(math.pi / 12), 2 + .25 * math.sin(math.pi / 12), 3, math.pi / 12],
                                 [1 + .25 * math.cos(math.pi / 12), 2 + .25 * math.sin(math.pi / 12), 3, math.pi / 12]],
            "actions": [2, 1, 0]}


def test_saved_states_keep_turns_forward_and_stop(episode):
    states = validate_episode(episode, {"floor_index": 2, "config_sha256": "agent", "elevation_m": 3}, ActionPlannerConfig())
    assert len(states) == len(episode["actions"]) + 1
    assert np.array_equal(states[-1], states[-2])


@pytest.mark.parametrize("damage", ["shape", "nan", "agent", "floor", "z", "count", "stop", "action", "turn", "motion", "id"])
def test_corrupt_episodes_are_rejected(episode, damage):
    if damage == "shape":
        episode["reference_states"][0].append(0)
    elif damage == "nan":
        episode["reference_states"][0][0] = float("nan")
    elif damage == "agent":
        episode["agent_config_sha256"] = "different"
    elif damage == "floor":
        episode["floor_index"] = 1
    elif damage == "z":
        episode["reference_states"][0][2] = 0
    elif damage == "count":
        episode["actions"].pop()
    elif damage == "stop":
        episode["actions"][0] = 0
    elif damage == "action":
        episode["actions"][0] = 5
    elif damage == "turn":
        episode["actions"][0] = 3
    elif damage == "motion":
        episode["reference_states"][2][0] += .1
    else:
        episode["episode_id"] = "../escape"
    with pytest.raises(ValueError):
        validate_episode(episode, {"floor_index": 2, "config_sha256": "agent", "elevation_m": 3}, ActionPlannerConfig())


@pytest.fixture
def observation_tasks(usd_inputs, episode):
    _, _, directory = usd_inputs
    navigation = load_sampling_inputs(directory)
    metadata = navigation["metadata"]
    episode["floor_index"] = 1
    episode["agent_config_sha256"] = metadata["config_sha256"]
    for state in episode["reference_states"]:
        state[2] = 0
    folder = directory / "tasks"
    folder.mkdir()
    other = {**copy.deepcopy(episode), "episode_id": "nav_other"}
    (folder / "episodes.jsonl").write_text(json.dumps(episode) + "\n" + json.dumps(other) + "\n")
    save_json(folder / "sampling_report.json", {
        "schema_version": "legoscene.navigation_tasks.v2", "navigation_directory": str(directory),
        "agent_config": metadata["config"], "input_sha256": navigation["input_sha256"], "accepted_episodes": 2,
        "config": {"planner": ActionPlannerConfig().model_dump()},
    })
    return folder, ObservationConfig(agent_id="dog", camera={"offset_m": [0, 0, .25]})


def test_observation_input_selection_and_provenance(observation_tasks):
    folder, config = observation_tasks
    inputs = load_observation_inputs(folder, config, ["nav_other"])
    assert [episode["episode_id"] for episode in inputs["episodes"]] == ["nav_other"]
    assert str(folder / "episodes.jsonl") in inputs["input_sha256"]
    assert str(folder / "sampling_report.json") in inputs["input_sha256"]
    with pytest.raises(ValueError, match="Unknown requested"):
        load_observation_inputs(folder, config, ["missing"])
    with pytest.raises(ValueError, match="agent"):
        load_observation_inputs(folder, config.model_copy(update={"agent_id": "other"}))


def test_observation_provenance_preserves_and_checks_extra_sampling_inputs(observation_tasks):
    from legoscene.assets.artvip import file_hash

    folder, config = observation_tasks
    manifest = folder / "asset_metadata.json"
    manifest.write_text('{"assets": []}')
    report_path = folder / "sampling_report.json"
    report = json.loads(report_path.read_text())
    report["input_sha256"][str(manifest)] = file_hash(manifest)
    save_json(report_path, report)
    inputs = load_observation_inputs(folder, config)
    assert inputs["input_sha256"][str(manifest)] == file_hash(manifest)
    manifest.write_text('{"assets": ["changed"]}')
    with pytest.raises(ValueError, match="changed after task sampling"):
        load_observation_inputs(folder, config)


@pytest.mark.parametrize("damage", ["schema", "agent", "map", "count", "duplicate", "motion", "source"])
def test_observation_loader_refuses_changed_or_corrupt_task_inputs(observation_tasks, damage):
    folder, config = observation_tasks
    path = folder / "sampling_report.json"
    report = json.loads(path.read_text())
    if damage == "schema":
        report["schema_version"] = "legoscene.navigation_tasks.v1"
    elif damage == "agent":
        report["agent_config"]["agent"]["collision_proxy"]["height_m"] = .8
    elif damage == "map":
        report["input_sha256"][str(folder.parent / "metadata.json")] = "changed"
    elif damage == "count":
        report["accepted_episodes"] = 3
    elif damage in {"duplicate", "motion"}:
        episodes_path = folder / "episodes.jsonl"
        episodes = [json.loads(line) for line in episodes_path.read_text().splitlines()]
        if damage == "duplicate":
            episodes[1]["episode_id"] = episodes[0]["episode_id"]
        else:
            episodes[0]["reference_states"][1][0] += 1
        episodes_path.write_text("\n".join(json.dumps(episode) for episode in episodes) + "\n")
    else:
        source = folder.parent / "scene.usda"
        source.write_text(source.read_text() + "\n# changed\n")
    save_json(path, report)
    with pytest.raises(ValueError):
        load_observation_inputs(folder, config)


def test_cli_refuses_existing_output_before_initializing_isaac(tmp_path):
    result = subprocess.run([sys.executable, "scripts/render_navigation.py", "--tasks", "unused",
                             "--config", "unused", "--output", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 2
    assert "output directory already exists" in result.stderr
    assert "isaacsim" not in result.stderr
