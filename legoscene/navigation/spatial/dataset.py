"""Portable 3-D VLN data with measured motion, calibrated RGB-D and convex labels."""
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from . import training_labels
from .geometry import locate
from .navigation_corridor import LABEL_VERSION as NAVIGATION_LABEL_VERSION
from .io import file_hash, identity, local_file, read, read_lines, safe_id, seal, verify_files, verify_identity, write, write_lines
from .pipeline import INST_SCHEMA, load_tasks
from .physics import load_observations, measured_camera_mount, validate_measured_passage, validate_recording
from ..locomotion.corridor import geometry_digest, validate as validate_corridor
from ..locomotion.trajectory import position_in_root

SCHEMA = "legoscene.vln_dataset.3d.v1"
SPLITS = ("train", "val", "test")

_NAVIGATION_PATHS = {
    "navigation_corridor": "navigation_corridor.json",
    "navigation_annotations": "navigation_annotations.jsonl",
    "training_corridor": "navigation_corridor.json",
    "training_annotations": "navigation_annotations.jsonl",
}


def navigation_metadata(indices):
    """Common data contract for new exports and offline label upgrades."""
    return {
        **training_labels.metadata(indices),
        "navigation_label_version": NAVIGATION_LABEL_VERSION,
        "navigation_episode_count": sum("navigation_corridor" in item for item in indices),
        "corridor_convention": (
            "World metres, Z up. The environment corridor supplies scene geometry and soft control margins. "
            "Where available, training_corridor and training_annotations point to the ordered measured navigation labels. "
            "Use frame.state_index for either annotation stream. Archived rollouts may also have an execution corridor."
        ),
    }


def _environment_annotations(spec, records):
    from .environment import locate_environment, validate_environment

    validate_environment(spec)
    positions = np.asarray([row["root_state"][:3] for row in records], dtype=float)
    if positions.shape != (len(records), 3) or not np.isfinite(positions).all():
        raise ValueError("Invalid measured positions for environment labels")
    memberships = locate_environment(spec, positions)
    return [
        {"state_index": i, "time_s": row["time_s"], "root_xyz_m": xyz.tolist(),
         "containing_cell_ids": ids, "covered": bool(ids)}
        for i, (row, xyz, ids) in enumerate(zip(records, positions, memberships, strict=True))
    ]


def write_navigation_labels(target, environment, environment_annotations, *, task):
    """Write the trajectory-local training targets without altering physical observations."""
    from .navigation_corridor import build_navigation_corridor

    target = Path(target)
    if any((target / name).exists() for name in set(_NAVIGATION_PATHS.values())):
        raise FileExistsError(f"Navigation labels already exist in {target}")
    corridor, rows = build_navigation_corridor(environment, environment_annotations, task=task)
    write(target / _NAVIGATION_PATHS["navigation_corridor"], corridor)
    write_lines(target / _NAVIGATION_PATHS["navigation_annotations"], rows)
    return {**_NAVIGATION_PATHS, "navigation_uncovered_state_count": sum(not row["covered"] for row in rows)}


def write_environment_labels(target, spec, records, *, task=None):
    """Write environment labels and, for a task export, measured navigation labels.

    Omitting task writes environment geometry only, without a training alias.
    """
    target = Path(target)
    if (target / "environment_corridor.json").exists() or (target / "environment_annotations.jsonl").exists():
        raise FileExistsError(f"Environment labels already exist in {target}")
    annotations = _environment_annotations(spec, records)
    write(target / "environment_corridor.json", spec)
    write_lines(target / "environment_annotations.jsonl", annotations)
    labels = {
        "environment_corridor": "environment_corridor.json",
        "environment_annotations": "environment_annotations.jsonl",
        "environment_uncovered_state_count": sum(not row["covered"] for row in annotations),
    }
    if task is not None:
        labels.update(write_navigation_labels(target, spec, annotations, task=task))
    return labels


def _check_environment_source(environment, execution):
    for key in ("scene_composition_sha256", "route_waypoints_sha256"):
        if not execution.get(key) or environment.get(key) != execution[key]:
            raise ValueError(f"Environment and execution corridors disagree on {key}")


def _check_environment_labels(base, folder, item, files, execution, records, *, episode, trajectory, version=None):
    navigation = version is not None
    paths = {"training_corridor": "environment_corridor.json",
             "environment_corridor": "environment_corridor.json",
             "environment_annotations": "environment_annotations.jsonl"}
    if execution is not None:
        paths["execution_corridor"] = "corridor.json"
    nav_count = "navigation_uncovered_state_count"
    extra = training_labels.check_paths(folder, item, episode, trajectory, version=version)
    if navigation:
        paths.update(_NAVIGATION_PATHS)
        paths.update(extra)
    elif (any(key in item for key in ("navigation_corridor", "navigation_annotations",
                                      "training_annotations", nav_count))
          or any((folder / name).exists() or str((folder / name).relative_to(base)) in files
                 for name in set(_NAVIGATION_PATHS.values()))):
        raise ValueError("Unexpected navigation labels without versioned metadata")
    count = "environment_uncovered_state_count"
    if not navigation and not (set(paths) | {count}).intersection(item) and not any(
        (folder / paths[key]).exists() for key in ("environment_corridor", "environment_annotations")
    ):
        return  # Portable datasets from before the environment layer.
    for key, name in paths.items():
        path = str((folder / name).relative_to(base))
        if item.get(key) != path or path not in files or local_file(base, path) != folder / name:
            raise ValueError(f"Missing or incorrect environment/navigation label path for {key}")
    environment = read(folder / "environment_corridor.json")
    if execution is not None:
        _check_environment_source(environment, execution)
    elif item.get("corridor") != item["environment_corridor"] or "execution_corridor" in item:
        raise ValueError("New environment labels must reference one geometry")
    expected = _environment_annotations(environment, records)
    if (read_lines(folder / "environment_annotations.jsonl") != expected
            or type(item.get(count)) is not int
            or item[count] != sum(not row["covered"] for row in expected)):
        raise ValueError("Environment labels do not match measured states")
    if navigation:
        from .navigation_corridor import build_navigation_corridor

        corridor, rows = build_navigation_corridor(environment, expected, task=item["task"], version=version)
        # Compare canonical JSON so booleans and indices cannot masquerade as
        # each other through Python's True == 1 / False == 0 equality.
        if (identity(read(folder / paths["navigation_corridor"])) != identity(corridor)
                or identity(read_lines(folder / paths["navigation_annotations"])) != identity(rows)
                or type(item.get(nav_count)) is not int
                or item[nav_count] != sum(not row["covered"] for row in rows)):
            raise ValueError("Navigation labels do not match measured states and environment")
        if extra:
            training_labels.verify_training(folder, item, corridor, rows, episode, records,
                                            trajectory["nominal_ground_route"])
    return environment, expected


def split_assignment(scenes, splits):
    if splits is None:
        return {scene: "train" for scene in scenes}
    if set(splits) != set(SPLITS):
        raise ValueError("Scene splits must define train, val and test")
    assigned = {}
    for name in SPLITS:
        for scene in splits[name]:
            if scene in assigned:
                raise ValueError("A scene cannot appear in multiple splits")
            assigned[scene] = name
    if set(assigned) != set(scenes):
        raise ValueError("Scene splits must cover exactly the exported scenes")
    return assigned


def export_dataset(sources, output, *, splits=None):
    from .quality import require_clean
    prepared, inputs, scenes = [], {}, set()
    for tasks, observations, instructions in sources:
        task_base, report, episodes = load_tasks(tasks)
        obs_base, obs = load_observations(observations)
        inst_base = Path(instructions).resolve()
        inst = verify_identity(read(inst_base / "generation_report.json"), INST_SCHEMA)
        verify_files(inst["input_sha256"])
        if (obs["tasks_identity"] != report["identity"] or inst["tasks_identity"] != report["identity"]
                or inst["observations_identity"] != obs["identity"]
                or file_hash(inst_base / "instructions.jsonl") != inst["instructions_sha256"]):
            raise ValueError("Source stage identity mismatch")
        if "quality_sha256" in inst:
            audit = inst_base / "trajectory_quality.json"
            if file_hash(audit) != inst["quality_sha256"]:
                raise ValueError("Source trajectory quality audit changed")
            inputs[str(audit)] = inst["quality_sha256"]
        instruction_items = read_lines(inst_base / "instructions.jsonl")
        instruction_by_id = {item["episode_id"]: item for item in instruction_items}
        obs_items = obs["episodes"]
        obs_by_id = {item["episode_id"]: item for item in obs_items}
        if len(instruction_by_id) != len(instruction_items) or len(instruction_items) != inst["episode_count"] or len(obs_by_id) != len(obs_items):
            raise ValueError("Duplicate/miscounted source episodes")
        task_ids = {task["episode_id"] for task in episodes}
        if set(obs_by_id) - task_ids or set(instruction_by_id) - task_ids:
            raise ValueError("Observations or instructions refer to unknown tasks")
        for path in [task_base/"sampling_report.json",task_base/"episodes.jsonl",obs_base/"metadata.json",
                     inst_base/"generation_report.json",inst_base/"instructions.jsonl"]:
            inputs[str(path)] = file_hash(path)
        for task in episodes:
            episode_id = task["episode_id"]
            if episode_id not in obs_by_id or episode_id not in instruction_by_id:
                continue
            item, instruction = obs_by_id[episode_id], instruction_by_id[episode_id]
            if item["status"] != "success" or not instruction["instruction"].strip():
                raise ValueError("Only successful episodes with instructions may be exported")
            if "environment_corridor" in task and "corridor" in task:
                _check_environment_source(task["environment_corridor"], task["corridor"])
            recording = local_file(obs_base, item["directory"])
            destination_id = safe_id(f"{task['scene_id']}_{episode_id}_{obs['identity'][:8]}")
            prepared.append((destination_id,task,instruction,recording))
            scenes.add(task["scene_id"])
    if not prepared:
        raise ValueError("No successful physical episodes to export")
    if len({item[0] for item in prepared}) != len(prepared):
        raise ValueError("Duplicate source episodes")
    assigned = split_assignment(scenes,splits)
    output = Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    (output/"episodes").mkdir(); (output/"splits").mkdir()
    indices=[]; frame_count=0; state_count=0
    # Keep just one measured trajectory in memory across a multi-building export.
    for dataset_id,task,instruction,source in prepared:
        meta, records, frames, annotations = validate_recording(source, task)
        quality = require_clean(task, records)
        if frames != read_lines(source/"frames.jsonl") or annotations != read_lines(source/"state_annotations.jsonl"):
            raise ValueError("Saved observations/labels differ from measured physics records")
        target=output/"episodes"/dataset_id; target.mkdir()
        for modality in ("rgb","depth"): (target/modality).mkdir()
        for frame in frames:
            for modality in ("rgb","depth"):
                path=local_file(source,frame[modality]);destination=local_file(target,frame[modality])
                shutil.copy2(path,destination)
        if "goal_mask" in frames[-1]:
            mask = frames[-1]["goal_mask"]
            shutil.copy2(local_file(source, mask), local_file(target, mask))
        environment_mode = "environment_corridor" in meta
        if not environment_mode:
            write(target/"corridor.json",task["corridor"])
        write(target/"episode.json",dict(meta,exported_episode_id=dataset_id,robot_traversal_verified=True,
                                        omitted_modalities=["overview"]))
        records = [{key:value for key,value in row.items() if key != "overview"} for row in records]
        write_lines(target/"steps.jsonl",records)
        write_lines(target/"frames.jsonl",frames)
        write_lines(target/"state_annotations.jsonl",annotations)
        trajectory={"episode_id":dataset_id,"source_episode_id":task["episode_id"],"task":task["task"],
                    "start_floor":task["start_floor"],"goal_floor":task["goal_floor"],
                    "reference_state_convention":"measured body-root [x,y,z,yaw], world Z-up metres/radians",
                    "reference_states":[row["root_state"][:3]+[frame_yaw(row["root_state"][3:7])] for row in records],
                    "timestamps_s":[row["time_s"] for row in records],
                    "commands_body_vx_vy_yaw_rate":[row["command"] for row in records[:-1]],
                    "nominal_ground_route":task["route"],
                    "planned_cell_path":([c["id"] for c in task["environment_corridor"]["cells"]]
                                         if environment_mode else task["planned_cell_path"]),
                    "robot_traversal_verified":True,"recording_kind":"physics_rollout"}
        if "navigation_source" in task:
            trajectory["navigation_source"] = task["navigation_source"]
        if "environment_corridor" in task:
            trajectory["navigation_label_version"] = NAVIGATION_LABEL_VERSION
        if "collection_profile" in task:
            if instruction.get("collection_profile") != task["collection_profile"]:
                raise ValueError("Task and instruction collection profiles differ")
            trajectory["collection_profile"] = task["collection_profile"]
        if meta.get("controller_kind"):
            trajectory["controller_kind"] = meta["controller_kind"]
        if "overhead_passage" in frames[-1]:
            trajectory["overhead_passage"] = frames[-1]["overhead_passage"]
        indices.append({"episode_id":dataset_id,"scene_id":task["scene_id"],"task":task["task"],
                        "instruction":instruction["instruction"],"language":instruction["language"],
                        "start_floor":task["start_floor"],"goal_floor":task["goal_floor"],
                        "trajectory":str((target/"trajectory.json").relative_to(output)),
                        "frames":str((target/"frames.jsonl").relative_to(output)),
                        "states":str((target/"steps.jsonl").relative_to(output)),
                        "corridor":str((target/("environment_corridor.json" if environment_mode else "corridor.json")).relative_to(output)),
                        "state_annotations":str((target/"state_annotations.jsonl").relative_to(output)),
                        "frame_count":len(frames),"state_count":len(records),"duration_s":records[-1]["time_s"],
                        "robot_traversal_verified":True,"split":assigned[task["scene_id"]]})
        indices[-1]["trajectory_quality"] = quality
        if "collection_profile" in task:
            for field in ("collection_profile", "short", "detailed", "provided_instruction"):
                if field in instruction:
                    indices[-1][field] = instruction[field]
        if "environment_corridor" in task:
            labels = write_environment_labels(target, task["environment_corridor"], records, task=task["task"])
            labels.update(training_labels.write_training(target, meta, records, task["route"], task=task["task"]))
            if "training_height_version" in labels:
                trajectory["training_height_version"] = labels["training_height_version"]
            item = indices[-1]
            if not environment_mode:
                item["execution_corridor"] = item["corridor"]
            for key, value in labels.items():
                item[key] = str((target / value).relative_to(output)) if isinstance(value, str) else value
        write(target/"trajectory.json",trajectory)
        frame_count+=len(frames);state_count+=len(records)
    write_lines(output/"episodes.jsonl",indices)
    for name in SPLITS:
        (output/"splits"/(name+".txt")).write_text("".join(item["episode_id"]+"\n" for item in indices if item["split"]==name))
    files={str(path.relative_to(output)):file_hash(path) for path in output.rglob("*") if path.is_file()}
    verify_files(inputs)
    metadata=seal({"schema_version":SCHEMA,"episode_count":len(indices),"frame_count":frame_count,
                   "state_count":state_count,"scene_count":len(scenes),"input_sha256":inputs,"files_sha256":files,
                   "control_hz":50,"physics_hz":200,"image_hz":10,
                    "control_interface":"body [vx,0,yaw_rate] and optional posture commands -> Go2 joint control",
                   "state_alignment":"50 Hz measured states; frame.state_index links RGB-D to a state; control_state_range_to_next=[start,end) indexes commands; terminal has no next range",
                   "environment_episode_count":sum("environment_corridor" in item for item in indices),
                   **navigation_metadata(indices),
                   "camera_convention":"world position; ROS optical quaternion wxyz; 3x3 pixel intrinsics",
                   "depth":{"type":"distance_to_image_plane","dtype":"float32","unit":"meter","invalid_value":0},
                   "portable_observations":True,"scene_assets_included":False,
                   "limitations":"Routes use a known map. Go2 follows planned waypoints without a high-level VLA. "
                                 "Successful simulation runs do not establish a statistical safety guarantee."})
    write(output/"metadata.json",metadata)
    validate_dataset(output)
    return metadata


def frame_yaw(quaternion):
    from ..locomotion.trajectory import yaw
    return yaw(quaternion)


def validate_dataset(directory):
    """Validate only packaged files; original source/model/scene paths may be gone."""
    base=Path(directory).resolve()
    meta=verify_identity(read(base/"metadata.json"),SCHEMA)
    verify_files({str(local_file(base,name)):sha for name,sha in meta["files_sha256"].items()})
    index=read_lines(base/"episodes.jsonl")
    if len(index)!=meta["episode_count"] or len({item["episode_id"] for item in index})!=len(index):
        raise ValueError("Invalid dataset episode IDs/count")
    if sum("environment_corridor" in item for item in index) != meta.get("environment_episode_count", 0):
        raise ValueError("Environment episode count mismatch")
    versioned = "navigation_label_version" in meta
    if versioned:
        if (type(meta["navigation_label_version"]) is not int
                or meta["navigation_label_version"] not in (1, NAVIGATION_LABEL_VERSION)
                or type(meta.get("navigation_episode_count")) is not int
                or meta["navigation_episode_count"] != meta.get("environment_episode_count")
                or meta["navigation_episode_count"] != sum("navigation_corridor" in item for item in index)):
            raise ValueError("Invalid navigation label version or episode count")
    elif "navigation_episode_count" in meta:
        raise ValueError("Missing navigation label version")
    training_labels.check_versions(meta, index)
    all_frames=0;all_states=0;scene_splits={}
    for item in index:
        episode_id=safe_id(item["episode_id"])
        folder=base/"episodes"/episode_id
        environment_mode = item["corridor"] == item.get("environment_corridor")
        expected={"trajectory":"trajectory.json","frames":"frames.jsonl","states":"steps.jsonl",
                  "corridor":"environment_corridor.json" if environment_mode else "corridor.json",
                  "state_annotations":"state_annotations.jsonl"}
        for key,name in expected.items():
            if local_file(base,item[key])!=folder/name:
                raise ValueError("Dataset index points to another episode")
        trajectory=read(folder/"trajectory.json");episode=read(folder/"episode.json")
        navigation = versioned and "environment_corridor" in item
        if (navigation != ("navigation_label_version" in trajectory)
                or navigation and (type(trajectory["navigation_label_version"]) is not int
                                   or trajectory["navigation_label_version"] != meta["navigation_label_version"]
                                   or item["task"] != trajectory["task"])):
            raise ValueError("Navigation label version or task differs from the trajectory")
        if "collection_profile" in trajectory or "collection_profile" in item:
            if (item.get("collection_profile") not in {"action", "journey"}
                    or item.get("collection_profile") != trajectory.get("collection_profile")
                    or not all(isinstance(item.get(key), dict) and
                               all(isinstance(item[key].get(lang), str) and item[key][lang].strip()
                                   for lang in ("zh", "en")) for key in ("short", "detailed"))):
                raise ValueError("Missing or invalid collection profile/instructions")
        camera_mount = measured_camera_mount(episode)
        frames=read_lines(folder/"frames.jsonl");records=read_lines(folder/"steps.jsonl")
        annotations=read_lines(folder/"state_annotations.jsonl")
        if "trajectory_quality" in item:
            from .quality import require_clean
            audit = require_clean(dict(task=item["task"], route=trajectory["nominal_ground_route"]), records)
            if audit != item["trajectory_quality"]:
                raise ValueError("Trajectory quality disagrees with measured states")
        if not environment_mode:
            spec=validate_corridor(read(folder/"corridor.json"))
            if (spec["static_geometry_check"].get("passed") is not True
                    or spec["static_geometry_check"].get("collision_count")!=0
                    or geometry_digest(spec)!=spec["static_geometry_check"]["corridor_geometry_sha256"]):
                raise ValueError("Packaged corridor certification is inconsistent")
        labels = _check_environment_labels(base, folder, item, meta["files_sha256"],
                                           None if environment_mode else spec, records,
                                           episode=episode, trajectory=trajectory,
                                           version=meta.get("navigation_label_version") if navigation else None)
        if environment_mode:
            from .environment import route_digest
            spec, measured = labels
            if (episode.get("environment_corridor") != spec
                    or spec["route_waypoints_sha256"] != route_digest(episode["route"]["waypoints"])
                    or episode["route"] != trajectory["nominal_ground_route"]):
                raise ValueError("Packaged environment geometry has different route or recording bindings")
            memberships = [row["containing_cell_ids"] for row in measured]
        if (episode.get("recording_kind")!="physics_rollout" or episode["status"]!="success"
                or not trajectory.get("robot_traversal_verified") or not item.get("robot_traversal_verified")
                or len(records)!=item["state_count"] or len(frames)!=item["frame_count"]
                or len(records)!=len(annotations) or len(records)!=len(trajectory["reference_states"])
                or len(records)-1!=len(trajectory["commands_body_vx_vy_yaw_rate"])
                or records[-1]["action_kind"]!="stop" or frames[-1]["state_index"]!=len(records)-1):
            raise ValueError("Incomplete or inconsistent physical dataset")
        previous=-1
        for i,(row,annotation,state) in enumerate(zip(records,annotations,trajectory["reference_states"])):
            if (row["index"]!=i or annotation["state_index"]!=i or row["time_s"]<=previous
                    or not np.allclose(row["root_state"][:3]+[frame_yaw(row["root_state"][3:7])],state,atol=1e-9,rtol=0)
                    or row.get("failure_reason") or row.get("base_contact_force_n", 0.) > 1.):
                raise ValueError("State/trajectory/3-D corridor alignment mismatch")
            if environment_mode:
                ids = memberships[i]
                cell_id = ids[0] if ids else None
                if (row["corridor"].get("inside") is not bool(ids)
                        or row["corridor"].get("containing_cell_ids") != ids
                        or row["corridor"].get("cell_id") != cell_id
                        or annotation["containing_cell_ids"] != ids
                        or annotation["cell_id"] != cell_id
                        or annotation["root_xyz_m"] != row["root_state"][:3]
                        or annotation["minimum_boundary_distance_m"] != row["corridor"]["root_slack_m"]):
                    raise ValueError("Measured environment annotations differ from recorded states")
            elif (not locate(spec["cells"],row["root_state"][:3])
                  or row["corridor"].get("inside") is not True):
                raise ValueError("State/trajectory/3-D corridor alignment mismatch")
            previous=row["time_s"]
        for i,frame in enumerate(frames):
            row=records[frame["state_index"]]
            if (frame["frame_index"]!=i or frame["time_s"]!=row["time_s"]
                    or not np.allclose(frame["body_state"],trajectory["reference_states"][frame["state_index"]],atol=1e-9,rtol=0)):
                raise ValueError("RGB-D frame is not aligned with its measured state")
            if frame["camera_pose"]!=row["camera_pose"] or frame["camera_intrinsics"]!=row["camera_intrinsics"]:
                raise ValueError("Camera pose/calibration differs from measured record")
            if np.linalg.norm(position_in_root(row["root_state"], frame["camera_pose"]["position_m"])
                              - camera_mount) > .005:
                raise ValueError("Packaged camera mount differs from synchronized measured root")
            if environment_mode and frame["containing_cell_ids"] != memberships[frame["state_index"]]:
                raise ValueError("RGB-D frame environment labels differ from measured state")
            if frame["control_state_range_to_next"]!=([frame["state_index"],frames[i+1]["state_index"]] if i+1<len(frames) else None):
                raise ValueError("Frame/control interval mismatch")
            rgb=local_file(folder,frame["rgb"]);depth=local_file(folder,frame["depth"])
            if file_hash(rgb)!=frame["rgb_sha256"] or file_hash(depth)!=frame["depth_sha256"]:
                raise ValueError("Observation frame checksum mismatch")
            with Image.open(rgb) as im:
                width,height=episode["camera_resolution"]
                if im.mode!="RGB" or im.size!=(width,height):raise ValueError("Invalid packaged RGB")
                im.verify()
            array=np.load(depth,allow_pickle=False)
            if (array.dtype!=np.float32 or array.shape!=(height,width)
                    or not np.isfinite(array).all() or np.any(array<0) or np.any(array>20)):
                raise ValueError("Invalid packaged metric depth")
        if "goal_mask" in frames[-1]:
            frame = frames[-1]
            mask = local_file(folder, frame["goal_mask"])
            if file_hash(mask) != frame["goal_mask_sha256"] or frame["goal_visibility"] != episode.get("goal_visibility"):
                raise ValueError("Packaged goal mask differs from the terminal observation")
        if "overhead_passage" in episode["route"]:
            passage = validate_measured_passage(episode["route"]["overhead_passage"], episode, records)
            if passage != frames[-1].get("overhead_passage") or passage != trajectory.get("overhead_passage"):
                raise ValueError("Packaged overhead-passage evidence differs from the measured trajectory")
        prior=scene_splits.setdefault(item["scene_id"],item["split"])
        if prior!=item["split"] or item["split"] not in SPLITS:
            raise ValueError("Scene leakage across dataset splits")
        all_frames+=len(frames);all_states+=len(records)
    for split in SPLITS:
        listed=(base/"splits"/(split+".txt")).read_text().splitlines()
        if listed!=[item["episode_id"] for item in index if item["split"]==split]:
            raise ValueError("Split membership mismatch")
    if all_frames!=meta["frame_count"] or all_states!=meta["state_count"] or len(scene_splits)!=meta["scene_count"]:
        raise ValueError("Dataset total count mismatch")
    return {"schema_version":SCHEMA,"status":"valid","episode_count":len(index),"frame_count":all_frames,
            "state_count":all_states,"scene_count":len(scene_splits)}
