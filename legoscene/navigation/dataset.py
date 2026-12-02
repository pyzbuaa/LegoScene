"""Package saved trajectories, observations and instructions as a portable VLN dataset."""

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from ..assets.artvip import file_hash
from ..scene.common import save_json
from .action_planner import ACTION_NAMES, ActionPlannerConfig
from .config import CameraConfig, NavigationConfig, ObservationConfig
from .goal_instructions import validate_styles
from .observations import validate_episode
from .sampling import identity


SCHEMA = "legoscene.vln_dataset.v1"
SPLITS = ("train", "val", "test")
DEPTH = {"type": "distance_to_image_plane", "unit": "meter", "dtype": "float32", "invalid_value": 0}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def relative_file(base, name):
    path = (base / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(base.resolve()):
        raise ValueError("Dataset file path escapes its directory")
    return path


def indexed(items, key):
    result = {item[key]: item for item in items}
    if len(result) != len(items):
        raise ValueError(f"Duplicate {key}")
    return result


def validate_goal_instruction(record, trajectory, language):
    goal = trajectory.get("relational_goal", {})
    if (record.get("goal_id") != trajectory.get("goal_id") or record.get("language") != language
            or record.get("target_prim_path") != trajectory["target_prim_path"]
            or record.get("goal", {}).get("object_1_id") != trajectory["target_prim_path"]
            or record["goal"].get("object_2_id") != goal.get("reference_id")
            or record["goal"].get("object_1_relation_to_2") != goal.get("relation")
            or trajectory["episode_id"] not in record.get("episode_ids", [])):
        raise ValueError("Goal instruction/trajectory association mismatch")
    validate_styles(json.dumps(record.get("augmented_instructions")))


def frame_files(folder, frames, trajectory, camera, *, verify_hashes=False):
    if len(frames) != len(trajectory["reference_states"]):
        raise ValueError("Observation count must equal trajectory state count (actions + 1)")
    width, height = camera.resolution
    files = []
    for index, frame in enumerate(frames):
        action = trajectory["actions"][index] if index < len(trajectory["actions"]) else None
        if (frame["state_index"] != index or frame["action_to_next"] != action
                or not np.allclose(frame["body_state"], trajectory["reference_states"][index], rtol=0, atol=1e-9)):
            raise ValueError("Frame/state/action alignment mismatch")
        pose = frame["camera_pose"]
        position = np.asarray(pose["position_m"], dtype=float)
        orientation = np.asarray(pose["orientation_xyzw"], dtype=float)
        if (position.shape != (3,) or orientation.shape != (4,)
                or not np.isfinite(position).all() or not np.isfinite(orientation).all()
                or not np.isclose(np.linalg.norm(orientation), 1, rtol=0, atol=1e-6)):
            raise ValueError("Invalid camera pose")
        rgb, depth = relative_file(folder, frame["rgb"]), relative_file(folder, frame["depth"])
        with Image.open(rgb) as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != (width, height):
                raise ValueError("RGB must be a PNG matching the camera resolution")
            image.verify()
        array = np.load(depth, allow_pickle=False)
        if array.dtype != np.float32 or array.shape != (height, width) or not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError("Depth must be finite nonnegative float32 [height, width] in meters")
        if verify_hashes and (file_hash(rgb) != frame["rgb_sha256"] or file_hash(depth) != frame["depth_sha256"]):
            raise ValueError("Dataset observation checksum mismatch")
        files.append((rgb, depth))
    return files


def load_source(tasks_directory, observations_directory, instructions_directory):
    tasks, observations, instructions = map(lambda path: Path(path).resolve(),
                                           (tasks_directory, observations_directory, instructions_directory))
    paths = {"sampling_report": tasks / "sampling_report.json", "trajectories": tasks / "episodes.jsonl",
             "observations_metadata": observations / "metadata.json", "instruction_run": instructions / "run.json",
             "instruction_report": instructions / "generation_report.json", "instructions": instructions / "instructions.jsonl"}
    if (instructions / "goal_inst_aug_enhance.json").exists():
        paths.update(goal_instructions=instructions / "goal_inst_aug_enhance.json",
                     goal_instruction_run=instructions / "goal_enhancement/run.json")
    hashes = {name: file_hash(path) for name, path in paths.items()}
    sampling = json.loads(paths["sampling_report"].read_text())
    obs = json.loads(paths["observations_metadata"].read_text())
    run = json.loads(paths["instruction_run"].read_text())
    report = json.loads(paths["instruction_report"].read_text())
    goal_records = {}
    if "goal_instructions" in paths:
        goal_run = json.loads(paths["goal_instruction_run"].read_text())
        goal_records = json.loads(paths["goal_instructions"].read_text())
        if (goal_run.get("schema_version") != "legoscene.navigation_goal_instructions.v1"
                or identity({key: value for key, value in goal_run.items() if key != "identity"}) != goal_run["identity"]
                or goal_run["input_sha256"] != run["input_sha256"] or goal_run["language"] != run["language"]
                or any(record.get("run_identity") != goal_run["identity"] for record in goal_records.values())):
            raise ValueError("Goal instruction run identity mismatch")
    if sampling.get("schema_version") != "legoscene.navigation_tasks.v2":
        raise ValueError("Dataset export requires navigation_tasks.v2")
    if obs.get("schema_version") != "legoscene.navigation_observations.v1" or obs.get("status") != "complete":
        raise ValueError("Dataset export requires completed observations")
    if (run.get("schema_version") != "legoscene.navigation_instructions.v1"
            or report.get("schema_version") != run["schema_version"] or report["run_identity"] != run["identity"]
            or identity({key: value for key, value in run.items() if key != "identity"}) != run["identity"]):
        raise ValueError("Instruction run identity mismatch")
    if (any(hashes[name] not in obs["input_sha256"].values() for name in ("sampling_report", "trajectories"))
            or any(hashes[name] not in run["input_sha256"].values()
                   for name in ("sampling_report", "trajectories", "observations_metadata"))
            or any(obs["input_sha256"].get(path) != checksum for path, checksum in sampling["input_sha256"].items())
            or any(run["input_sha256"].get(path) != checksum for path, checksum in obs["input_sha256"].items())):
        raise ValueError("Source stages do not refer to the same task/observation files")
    agent = NavigationConfig.model_validate(sampling["agent_config"])
    observation_config = ObservationConfig.model_validate(obs["config"])
    if (agent.identity() != obs["source_agent_config_sha256"] or observation_config.identity() != obs["config_sha256"]
            or agent.agent.id != observation_config.agent_id):
        raise ValueError("Source agent or camera configuration mismatch")
    if any(obs["depth"].get(key) != value for key, value in DEPTH.items()):
        raise ValueError("Unsupported source depth convention")
    planner = ActionPlannerConfig.model_validate(sampling["config"]["planner"])
    episodes = indexed(read_jsonl(paths["trajectories"]), "episode_id")
    observation_items = indexed(obs["episodes"], "episode_id")
    instruction_items = indexed(read_jsonl(paths["instructions"]), "episode_id")
    indexed(list(instruction_items.values()), "instruction_id")
    if (len(episodes) != sampling["accepted_episodes"] or set(observation_items) - set(episodes)
            or set(instruction_items) - set(episodes)
            or len(observation_items) != obs["episode_count"] or sum(item["frame_count"] for item in observation_items.values()) != obs["frame_count"]
            or len(instruction_items) != report["counts"]["generated"]
            or {key for key, item in report["episodes"].items() if item["status"] == "generated"} != set(instruction_items)):
        raise ValueError("Source episode IDs or reported counts do not match")
    usd_hashes = sorted(checksum for path, checksum in obs["input_sha256"].items()
                        if Path(path).suffix.lower() in {".usd", ".usda", ".usdc", ".usdz"})
    if not usd_hashes or obs["input_sha256"].get(obs["source_usd"]) not in usd_hashes:
        raise ValueError("Source USD identity is missing")
    scene_id = "scene_" + identity(usd_hashes)[7:31]
    source_id = "source_" + identity(hashes)[7:31]
    camera_hash = identity(observation_config.camera.model_dump())
    records, skipped = [], []
    for episode_id, trajectory in episodes.items():
        reason = "missing_observations" if episode_id not in observation_items else "missing_instruction" if episode_id not in instruction_items else None
        if reason:
            skipped.append({"episode_id": episode_id, "reason": reason})
            continue
        state = trajectory["reference_states"][0]
        validate_episode(trajectory, {"floor_index": trajectory["floor_index"], "elevation_m": state[2],
                                      "config_sha256": agent.identity()}, planner)
        item, instruction = observation_items[episode_id], instruction_items[episode_id]
        if (instruction["run_identity"] != run["identity"] or instruction["language"] != run["language"]
                or not isinstance(instruction["instruction"], str) or not instruction["instruction"].strip()
                or instruction["response"]["target_prim_path"] != trajectory["target_prim_path"]
                or item["goal_visibility"]["target_prim_path"] != trajectory["target_prim_path"]):
            raise ValueError("Instruction/target association mismatch")
        frames_path = relative_file(observations, item["frames"])
        if file_hash(frames_path) not in run["input_sha256"].values():
            raise ValueError("Observation frames changed after instruction generation")
        frames = read_jsonl(frames_path)
        if len(frames) != item["frame_count"]:
            raise ValueError("Reported observation count mismatch")
        files = frame_files(frames_path.parent, frames, trajectory, observation_config.camera)
        for index in instruction["frame_indices"]:
            if type(index) is not int or not 0 <= index < len(files) or file_hash(files[index][0]) not in run["input_sha256"].values():
                raise ValueError("Instruction RGB evidence changed or has an invalid frame index")
        entry = {"episode_id": episode_id, "scene_id": scene_id, "floor_index": trajectory["floor_index"],
                 "source_id": source_id, "agent_config_sha256": agent.identity(), "camera_config_sha256": camera_hash,
                 "target_prim_path": trajectory["target_prim_path"], "goal_visibility": item["goal_visibility"],
                 "instruction": {"instruction_id": instruction["instruction_id"], "language": instruction["language"],
                                 "text": instruction["instruction"]},
                 "trajectory": f"episodes/{episode_id}/trajectory.json", "observations": f"episodes/{episode_id}/frames.jsonl",
                 "num_actions": len(trajectory["actions"]), "num_observations": len(frames)}
        if trajectory.get("goal_id") in goal_records:
            goal_record = goal_records[trajectory["goal_id"]]
            validate_goal_instruction(goal_record, trajectory, instruction["language"])
            entry["goal_instruction"] = {key: goal_record[key] for key in
                ("goal_id", "language", "target_prim_path", "episode_ids", "goal", "augmented_instructions")}
        records.append({"entry": entry, "trajectory": trajectory, "frames": frames, "files": files})
    return {"records": records, "skipped": skipped, "paths": paths, "hashes": hashes,
            "scene_id": scene_id, "usd_hashes": usd_hashes, "source_id": source_id,
            "agent_hash": agent.identity(), "agent": agent.model_dump(), "camera_hash": camera_hash,
            "camera": observation_config.camera.model_dump(), "depth": obs["depth"],
            "provenance": {"scene_id": scene_id, "files_sha256": hashes, "sampling_config": sampling["config"],
                           "observation_config": observation_config.model_dump(), "instruction_run_identity": run["identity"],
                           "model": run["model"], "prompt_version": run["prompt_version"]}}


def scene_splits(scene_ids, specification=None):
    result = {"train": sorted(scene_ids), "val": [], "test": []} if specification is None else specification
    if not isinstance(result, dict) or set(result) != set(SPLITS) or any(not isinstance(result[name], list) for name in SPLITS):
        raise ValueError("Scene splits must provide train/val/test lists")
    names = [scene for split in SPLITS for scene in result[split]]
    if len(names) != len(set(names)) or set(names) != set(scene_ids):
        raise ValueError("Scene splits must cover every scene exactly once without overlap")
    return result


def validate_dataset(directory, metadata=None):
    """Validate a packaged dataset without reading any original scene or generation folders."""
    root = Path(directory).resolve()
    metadata = json.loads((root / "metadata.json").read_text()) if metadata is None else metadata
    if (metadata["schema_version"] != SCHEMA or metadata["status"] != "complete"
            or file_hash(root / "episodes.jsonl") != metadata["episodes_sha256"]):
        raise ValueError("Dataset schema or index checksum mismatch")
    entries = indexed(read_jsonl(root / "episodes.jsonl"), "episode_id")
    if {entry["scene_id"] for entry in entries.values()} != set(metadata["scenes"]) or metadata["scene_count"] != len(metadata["scenes"]):
        raise ValueError("Dataset scene membership/count mismatch")
    if any(metadata["depth"].get(key) != value for key, value in DEPTH.items()):
        raise ValueError("Unsupported dataset depth convention")
    indexed([entry["instruction"] for entry in entries.values()], "instruction_id")
    split_scenes = scene_splits(set(metadata["scenes"]), metadata["scene_splits"])
    total = 0
    for episode_id, entry in entries.items():
        if metadata["sources"][entry["source_id"]]["scene_id"] != entry["scene_id"] or not entry["instruction"]["text"].strip():
            raise ValueError("Dataset source or instruction association mismatch")
        trajectory_path = relative_file(root, entry["trajectory"])
        frames_path = relative_file(root, entry["observations"])
        if file_hash(trajectory_path) != entry["trajectory_sha256"] or file_hash(frames_path) != entry["observations_sha256"]:
            raise ValueError("Dataset episode checksum mismatch")
        trajectory = json.loads(trajectory_path.read_text())
        if trajectory["episode_id"] != episode_id or trajectory["target_prim_path"] != entry["target_prim_path"]:
            raise ValueError("Dataset trajectory association mismatch")
        if "goal_instruction" in entry:
            validate_goal_instruction(entry["goal_instruction"], trajectory, entry["instruction"]["language"])
        camera = CameraConfig.model_validate(metadata["camera_configs"][entry["camera_config_sha256"]])
        if identity(camera.model_dump()) != entry["camera_config_sha256"]:
            raise ValueError("Dataset camera configuration hash mismatch")
        agent = NavigationConfig.model_validate(metadata["agent_configs"][entry["agent_config_sha256"]])
        if agent.identity() != entry["agent_config_sha256"]:
            raise ValueError("Dataset agent configuration hash mismatch")
        planner = ActionPlannerConfig.model_validate(metadata["sources"][entry["source_id"]]["sampling_config"]["planner"])
        validate_episode(trajectory, {"floor_index": entry["floor_index"], "elevation_m": trajectory["reference_states"][0][2],
                                      "config_sha256": agent.identity()}, planner)
        frames = read_jsonl(frames_path)
        if len(trajectory["actions"]) != entry["num_actions"] or len(frames) != entry["num_observations"]:
            raise ValueError("Dataset episode count mismatch")
        frame_files(frames_path.parent, frames, trajectory, camera, verify_hashes=True)
        total += len(frames)
    for split, scenes in split_scenes.items():
        ids = (root / "splits" / f"{split}.txt").read_text().splitlines()
        expected = {key for key, entry in entries.items() if entry["scene_id"] in scenes}
        if len(ids) != len(set(ids)) or set(ids) != expected:
            raise ValueError("Dataset split membership mismatch")
    if metadata["episode_count"] != len(entries) or metadata["frame_count"] != total:
        raise ValueError("Dataset aggregate count mismatch")
    return {"episode_count": len(entries), "frame_count": total, "scene_count": len(metadata["scenes"])}


def export_dataset(sources, output_directory, *, splits=None):
    output = Path(output_directory).resolve()
    if output.exists():
        raise ValueError("Output directory already exists")
    loaded = [load_source(*source) for source in sources]
    records = sorted((record for source in loaded for record in source["records"]), key=lambda record: record["entry"]["episode_id"])
    if not records:
        raise ValueError("No complete episodes to export")
    indexed([record["entry"] for record in records], "episode_id")
    indexed([record["entry"]["instruction"] for record in records], "instruction_id")
    scenes = {record["entry"]["scene_id"] for record in records}
    assigned = scene_splits(scenes, splits)
    output.mkdir(parents=True)
    entries = []
    for record in records:
        entry = dict(record["entry"])
        folder = output / "episodes" / entry["episode_id"]
        (folder / "rgb").mkdir(parents=True)
        (folder / "depth").mkdir()
        save_json(folder / "trajectory.json", record["trajectory"])
        frames = []
        for index, (frame, files) in enumerate(zip(record["frames"], record["files"])):
            copied = dict(frame)
            for kind, source_path, suffix in zip(("rgb", "depth"), files, ("png", "npy")):
                relative = f"{kind}/{index:06d}.{suffix}"
                checksum = file_hash(source_path)
                shutil.copyfile(source_path, folder / relative)
                if file_hash(folder / relative) != checksum:
                    raise ValueError("Source observation changed during copy")
                copied[kind], copied[kind + "_sha256"] = relative, checksum
            frames.append(copied)
        with (folder / "frames.jsonl").open("w", encoding="utf-8") as stream:
            for frame in frames:
                stream.write(json.dumps(frame, allow_nan=False) + "\n")
        entry.update(trajectory_sha256=file_hash(folder / "trajectory.json"), observations_sha256=file_hash(folder / "frames.jsonl"))
        entries.append(entry)
    with (output / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for entry in entries:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    (output / "splits").mkdir()
    for split, scene_ids in assigned.items():
        ids = [entry["episode_id"] for entry in entries if entry["scene_id"] in scene_ids]
        (output / "splits" / f"{split}.txt").write_text("".join(value + "\n" for value in ids))
    for source in loaded:
        for name, path in source["paths"].items():
            if file_hash(path) != source["hashes"][name]:
                raise ValueError("Source metadata changed during dataset export")
    metadata = {"schema_version": SCHEMA, "status": "complete", "episode_count": len(entries),
                "frame_count": sum(entry["num_observations"] for entry in entries), "scene_count": len(scenes),
                "episodes_sha256": file_hash(output / "episodes.jsonl"), "scene_splits": assigned,
                "scenes": {source["scene_id"]: {"usd_layer_sha256": source["usd_hashes"]} for source in loaded if source["scene_id"] in scenes},
                "agent_configs": {source["agent_hash"]: source["agent"] for source in loaded},
                "camera_configs": {source["camera_hash"]: source["camera"] for source in loaded},
                "sources": {source["source_id"]: source["provenance"] for source in loaded},
                "depth": loaded[0]["depth"], "actions": ACTION_NAMES,
                "coordinate_convention": "meters; Z up; reference_states=[x,y,z,yaw]; yaw radians CCW about +Z",
                "camera_pose_convention": "USD axes: +X right,+Y up,-Z forward; quaternion xyzw",
                "state_alignment": "N actions, N+1 frames; frame[t].action_to_next=actions[t]; final action_to_next=null",
                "path_convention": "episode paths relative to dataset root; RGB/depth paths relative to frames.jsonl directory",
                "semantic_review": "not_performed",
                "skipped": [{"source_id": source["source_id"], **item} for source in loaded for item in source["skipped"]]}
    validate_dataset(output, metadata)
    save_json(output / "metadata.json", metadata)
    return metadata
