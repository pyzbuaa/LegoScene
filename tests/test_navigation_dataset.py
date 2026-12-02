import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from legoscene.assets.artvip import file_hash
from legoscene.navigation.config import NavigationConfig
from legoscene.navigation.dataset import export_dataset, load_source, scene_splits, validate_dataset
from legoscene.navigation.instructions import generate_instructions, load_instruction_inputs
from legoscene.navigation.goal_instructions import generate_goal_instructions
from legoscene.navigation.sampling import identity
from legoscene.scene.common import save_json
from test_navigation_instructions import FakeKimi, instruction_inputs
from test_navigation_observations import episode, observation_tasks
from test_navigation_sampling import usd_inputs
from test_goal_instructions import GoalKimi


@pytest.fixture
def source(instruction_inputs, tmp_path):
    _, observations, tasks = instruction_inputs
    report = json.loads((observations / "metadata.json").read_text())
    sampling = json.loads((tasks / "sampling_report.json").read_text())
    report.update(source_agent_config_sha256=NavigationConfig.model_validate(sampling["agent_config"]).identity(),
                  source_usd=str(tasks.parent / "scene.usda"), episode_count=len(report["episodes"]),
                  frame_count=sum(item["frame_count"] for item in report["episodes"]),
                  depth={"type": "distance_to_image_plane", "unit": "meter", "dtype": "float32", "invalid_value": 0})
    for item in report["episodes"]:
        frames_path = observations / item["frames"]
        (frames_path.parent / "depth").mkdir()
        frames = [json.loads(line) for line in frames_path.read_text().splitlines()]
        for index, frame in enumerate(frames):
            frame["depth"] = f"depth/{index:06d}.npy"
            frame["camera_pose"] = {"position_m": [*frame["body_state"][:2], .25], "orientation_xyzw": [0, 0, 0, 1]}
            np.save(frames_path.parent / frame["depth"], np.full((224, 224), 1.25, dtype=np.float32))
        frames_path.write_text("\n".join(json.dumps(frame) for frame in frames) + "\n")
    save_json(observations / "metadata.json", report)
    instructions = tmp_path / "instructions"
    inputs = load_instruction_inputs(observations, tasks, 30)
    generate_instructions(inputs, FakeKimi(), instructions)
    return tasks, observations, instructions


def test_export_copies_complete_samples_and_survives_relocation_without_sources(source, tmp_path):
    dataset = tmp_path / "dataset"
    source_rgb = source[1] / "episodes/nav_test/rgb/000000.png"
    source_depth = source[1] / "episodes/nav_test/depth/000000.npy"
    rgb_hash, depth_hash = file_hash(source_rgb), file_hash(source_depth)
    metadata = export_dataset([source], dataset)
    assert metadata["episode_count"] == 2 and metadata["frame_count"] == 8
    assert len((dataset / "splits/train.txt").read_text().splitlines()) == 2
    assert not (dataset / "splits/val.txt").read_text() and not (dataset / "splits/test.txt").read_text()
    assert file_hash(dataset / "episodes/nav_test/rgb/000000.png") == rgb_hash
    assert file_hash(dataset / "episodes/nav_test/depth/000000.npy") == depth_hash
    text = (dataset / "metadata.json").read_text() + (dataset / "episodes.jsonl").read_text()
    assert str(tmp_path) not in text and "do-not-leak" not in text
    relocated = tmp_path / "elsewhere/dataset"
    relocated.parent.mkdir()
    shutil.move(dataset, relocated)
    for folder in source:
        shutil.rmtree(folder)
    for name in ("scene.usda", "scene.json", "metadata.json", "occupancy.npy", "edges.npy"):
        (tmp_path / name).unlink()
    assert validate_dataset(relocated) == {"episode_count": 2, "frame_count": 8, "scene_count": 1}
    result = subprocess.run([sys.executable, "scripts/export_navigation_dataset.py", "--verify", str(relocated)],
                            capture_output=True, text=True)
    assert result.returncode == 0 and json.loads(result.stdout)["episode_count"] == 2


def test_missing_instructions_are_reported_and_remaining_samples_are_exported(source, tmp_path):
    tasks, observations, instructions = source
    path = instructions / "instructions.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    path.write_text(json.dumps(records[0]) + "\n")
    report_path = instructions / "generation_report.json"
    report = json.loads(report_path.read_text())
    missing = records[1]["episode_id"]
    report["counts"]["generated"] = 1
    report["counts"]["failed"] = 1
    report["episodes"][missing] = {"status": "failed"}
    report["status"] = "partial"
    save_json(report_path, report)
    metadata = export_dataset([source], tmp_path / "partial")
    assert metadata["episode_count"] == 1
    assert metadata["skipped"][0]["episode_id"] == missing and metadata["skipped"][0]["reason"] == "missing_instruction"


@pytest.fixture
def enhanced_source(source, tmp_path):
    tasks, observations, _ = source
    episodes_path = tasks / "episodes.jsonl"
    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines()]
    for item in episodes:
        item.update(goal_id="goal_shared", relational_goal={"target_id": item["target_prim_path"],
                    "reference_id": "/World/Chair", "reference_category": "chair", "relation": "near"})
    episodes_path.write_text("\n".join(json.dumps(item) for item in episodes) + "\n")
    targets = json.loads((tasks / "targets.json").read_text())
    targets[0]["room_id"] = "main"
    save_json(tasks / "targets.json", targets)
    metadata = json.loads((observations / "metadata.json").read_text())
    metadata["input_sha256"][str(episodes_path)] = file_hash(episodes_path)
    save_json(observations / "metadata.json", metadata)
    inputs = load_instruction_inputs(observations, tasks, 30)
    instructions = tmp_path / "enhanced_instructions"
    generate_instructions(inputs, FakeKimi(), instructions)
    generate_goal_instructions(inputs, GoalKimi(), instructions)
    return tasks, observations, instructions


def test_enhanced_goal_styles_survive_export_without_sources(enhanced_source, tmp_path):
    output = tmp_path / "enhanced_dataset"
    export_dataset([enhanced_source], output)
    entries = [json.loads(line) for line in (output / "episodes.jsonl").read_text().splitlines()]
    for entry in entries:
        goal = entry["goal_instruction"]
        assert goal["goal_id"] == "goal_shared"
        assert set(goal["augmented_instructions"]) == {"formal", "natural", "casual"}
    for folder in enhanced_source:
        shutil.rmtree(folder)
    assert validate_dataset(output)["episode_count"] == 2


@pytest.mark.parametrize("damage", ["reference", "styles", "run"])
def test_enhanced_goal_provenance_and_association_are_checked(enhanced_source, damage):
    path = enhanced_source[2] / "goal_inst_aug_enhance.json"
    records = json.loads(path.read_text())
    goal = records["goal_shared"]
    if damage == "reference":
        goal["goal"]["object_2_id"] = "/World/Wrong"
    elif damage == "styles":
        goal["augmented_instructions"].pop("casual")
    else:
        goal["run_identity"] = "wrong"
    save_json(path, records)
    with pytest.raises(ValueError, match="Goal"):
        load_source(*enhanced_source)


def test_duplicate_episodes_and_existing_output_are_refused(source, tmp_path):
    with pytest.raises(ValueError, match="already exists"):
        export_dataset([source], tmp_path)
    with pytest.raises(ValueError, match="Duplicate episode_id"):
        export_dataset([source, source], tmp_path / "duplicate")
    assert not (tmp_path / "duplicate").exists()


@pytest.mark.parametrize("splits", [
    {"train": ["a"], "val": ["a"], "test": ["b"]},
    {"train": ["a", "a", "b"], "val": [], "test": []},
    {"train": ["a"], "val": [], "test": []},
    {"train": ["a", "b", "unknown"], "val": [], "test": []},
    {"train": ["a", "b"], "test": []},
])
def test_scene_splits_reject_overlap_missing_and_unknown_scenes(splits):
    with pytest.raises(ValueError):
        scene_splits({"a", "b"}, splits)


def test_scene_split_assigns_whole_scene_to_validation(source, tmp_path):
    scene_id = load_source(*source)["scene_id"]
    output = tmp_path / "val_dataset"
    export_dataset([source], output, splits={"train": [], "val": [scene_id], "test": []})
    assert not (output / "splits/train.txt").read_text()
    assert len((output / "splits/val.txt").read_text().splitlines()) == 2
    validate_dataset(output)


def test_multiple_scene_sources_are_merged_with_disjoint_scene_splits(source, tmp_path):
    second = tuple(tmp_path / "second" / name for name in ("tasks", "observations", "instructions"))
    for original, destination in zip(source, second):
        shutil.copytree(original, destination)
    tasks, observations, instructions = second
    episodes_path = tasks / "episodes.jsonl"
    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines()]
    renames = {item["episode_id"]: "second_" + item["episode_id"] for item in episodes}
    for item in episodes:
        item["episode_id"] = renames[item["episode_id"]]
    episodes_path.write_text("\n".join(json.dumps(item) for item in episodes) + "\n")
    metadata_path = observations / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["input_sha256"][metadata["source_usd"]] = "sha256:" + "a" * 64
    sampling_path = tasks / "sampling_report.json"
    sampling = json.loads(sampling_path.read_text())
    sampling["input_sha256"][metadata["source_usd"]] = "sha256:" + "a" * 64
    save_json(sampling_path, sampling)
    metadata["input_sha256"][str(source[0] / "sampling_report.json")] = file_hash(sampling_path)
    metadata["input_sha256"][str(source[0] / "episodes.jsonl")] = file_hash(episodes_path)
    for item in metadata["episodes"]:
        original_id = item["episode_id"]
        item["episode_id"] = renames[original_id]
        (observations / "episodes" / original_id).rename(observations / "episodes" / item["episode_id"])
        item["frames"] = item["frames"].replace(original_id, item["episode_id"])
        item["goal_mask"] = item["goal_mask"].replace(original_id, item["episode_id"])
    save_json(metadata_path, metadata)
    run_path = instructions / "run.json"
    run = json.loads(run_path.read_text())
    run["input_sha256"][metadata["source_usd"]] = "sha256:" + "a" * 64
    run["input_sha256"][str(source[0] / "sampling_report.json")] = file_hash(sampling_path)
    run["input_sha256"][str(source[0] / "episodes.jsonl")] = file_hash(episodes_path)
    run["input_sha256"][str(source[1] / "metadata.json")] = file_hash(metadata_path)
    run["identity"] = identity({key: value for key, value in run.items() if key != "identity"})
    save_json(run_path, run)
    report_path = instructions / "generation_report.json"
    report = json.loads(report_path.read_text())
    report["run_identity"] = run["identity"]
    report["episodes"] = {renames[key]: value for key, value in report["episodes"].items()}
    save_json(report_path, report)
    records_path = instructions / "instructions.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    for item in records:
        item["episode_id"] = renames[item["episode_id"]]
        item["response"]["episode_id"] = item["episode_id"]
        item["instruction_id"] = "second_" + item["instruction_id"]
        item["run_identity"] = run["identity"]
    records_path.write_text("\n".join(json.dumps(item) for item in records) + "\n")
    first_id, second_id = load_source(*source)["scene_id"], load_source(*second)["scene_id"]
    output = tmp_path / "combined"
    export_dataset([source, second], output, splits={"train": [first_id], "val": [], "test": [second_id]})
    assert validate_dataset(output) == {"episode_count": 4, "frame_count": 16, "scene_count": 2}
    assert len((output / "splits/train.txt").read_text().splitlines()) == 2
    assert all(key.startswith("second_") for key in (output / "splits/test.txt").read_text().splitlines())


@pytest.mark.parametrize("damage", ["depth_shape", "depth_dtype", "depth_nan", "depth_negative", "pose", "frames", "path", "rgb", "target", "provenance"])
def test_invalid_source_data_is_rejected_before_export(source, tmp_path, damage):
    tasks, observations, instructions = source
    folder = observations / "episodes/nav_test"
    frames = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
    if damage.startswith("depth_"):
        array = np.ones((224, 224), dtype=np.float32)
        if damage == "depth_shape":
            array = array[:10]
        elif damage == "depth_dtype":
            array = array.astype(np.float64)
        elif damage == "depth_nan":
            array[0, 0] = np.nan
        else:
            array[0, 0] = -1
        np.save(folder / "depth/000000.npy", array)
    elif damage == "pose":
        frames[0]["camera_pose"]["orientation_xyzw"] = [0, 0, 0, 0]
    elif damage == "frames":
        frames.pop()
    elif damage == "path":
        frames[0]["rgb"] = "../../../../outside.png"
    elif damage == "rgb":
        Image.new("RGB", (224, 224), "red").save(folder / "rgb/000000.png")
    elif damage == "target":
        path = instructions / "instructions.jsonl"
        items = [json.loads(line) for line in path.read_text().splitlines()]
        items[0]["response"]["target_prim_path"] = "/World/Other"
        path.write_text("\n".join(json.dumps(item) for item in items) + "\n")
    else:
        path = observations / "metadata.json"
        report = json.loads(path.read_text())
        report["input_sha256"] = {}
        save_json(path, report)
    if damage in {"pose", "frames", "path"}:
        (folder / "frames.jsonl").write_text("\n".join(json.dumps(frame) for frame in frames) + "\n")
    with pytest.raises(ValueError):
        export_dataset([source], tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("damage", ["rgb", "depth", "index", "split"])
def test_packaged_data_corruption_is_detected(source, tmp_path, damage):
    output = tmp_path / "dataset"
    export_dataset([source], output)
    if damage == "rgb":
        Image.new("RGB", (224, 224), "red").save(output / "episodes/nav_test/rgb/000000.png")
    elif damage == "depth":
        np.save(output / "episodes/nav_test/depth/000000.npy", np.zeros((224, 224), dtype=np.float32))
    elif damage == "index":
        with (output / "episodes.jsonl").open("a") as stream:
            stream.write("\n")
    else:
        (output / "splits/train.txt").write_text("nav_test\n")
    with pytest.raises(ValueError):
        validate_dataset(output)
