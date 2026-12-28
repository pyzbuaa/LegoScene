"""Execute the original Go2 controller, then index actual physics observations."""
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from .geometry import locate
from .environment import locate_environment
from .io import file_hash, local_file, read, seal, verify_files, verify_identity, write, write_lines
from .pipeline import OBS_SCHEMA, load_tasks
from ..locomotion.corridor import load_corridor, slack
from ..locomotion.environment_control import DEFAULT_MARGIN_M, load_environment, stair_segment
from ..locomotion.run import GOAL_YAW_TOLERANCE_RAD, validate_route
from ..locomotion.trajectory import load, position_in_root, wrap, yaw


def measured_camera_mount(metadata):
    """Validate the one-time rig calibration for frame alignment checks."""
    # Archived low-clearance recordings use a different, fixed camera rig.
    archived = metadata.get("controller_kind") == "walk_these_ways_go2"
    nominal = (.36, 0., .055) if archived else (.1, 0., .5)
    if archived and metadata.get("camera_mount_position_base_m") != list(nominal):
        raise ValueError("Unexpected camera mount in archived recording")
    calibration = metadata.get("camera_mount_calibration")
    if calibration is None:
        return np.asarray(nominal)
    if metadata.get("camera_mount_position_base_m") != list(nominal):
        raise ValueError("Unexpected configured camera mount")
    reference = position_in_root(calibration["root_pose"], calibration["camera_position_m"])
    measured = np.asarray(calibration["mount_position_root_m"], dtype=float)
    if (measured.shape != (3,) or not np.isfinite(measured).all()
            or np.linalg.norm(reference - measured) > 1e-6
            or np.linalg.norm(np.asarray(nominal) - measured) > .025):
        raise ValueError("Invalid rigid camera mount calibration")
    return measured


def validate_recording(directory, task, *, require_depth=True):
    """Validate a completed physical trajectory and its recorded geometry."""
    directory = Path(directory).resolve()
    metadata, records = load(directory)
    if metadata.get("recording_kind") != "physics_rollout":
        raise ValueError("Only a new physics rollout can be a physical observation")
    if metadata["status"] != "success" or records[-1]["action_kind"] != "stop":
        raise ValueError("Physical episode did not successfully reach its terminal region")
    if metadata["route"]["waypoints"] != task["route"]["waypoints"]:
        raise ValueError("Physical route differs from the sampled task")
    if Path(metadata["scene"]).resolve() != Path(task["scene_usd"]).resolve():
        raise ValueError("Physical episode belongs to another scene")
    environment_mode = "environment_corridor" in metadata
    if environment_mode:
        expected = task["environment_corridor"]
        layers = task.get("corridor", {}).get("scene_layers_sha256")
        spec = load_environment(directory / "environment_corridor.json",
                                task["scene_usd"], task["route"], layers=layers)
        if spec != expected or metadata["environment_corridor"] != expected:
            raise ValueError("Physical environment differs from the sampled task")
        memberships = locate_environment(spec, [row["root_state"][:3] for row in records])
        margin = task["route"].get("environment_margin_m", DEFAULT_MARGIN_M)
        stair_margin = task["route"].get("stair_edge_margin_m", margin)
        if (metadata.get("environment_margin_m") != margin
                or metadata.get("stair_edge_margin_m", margin) != stair_margin
                or metadata["route"].get("stair_edge_margin_m", margin) != stair_margin):
            raise ValueError("Physical edge margin differs from the sampled task")
    else:
        if metadata.get("safety_corridor") != task["corridor"]:
            raise ValueError("Physical corridor differs from the sampled task")
        spec = load_corridor(directory / "corridor.json", scene=task["scene_usd"], route=task["route"])
        if spec != task["corridor"]:
            raise ValueError("Observation corridor differs from task")
    cells = spec["cells"]
    camera_mount = measured_camera_mount(metadata)
    frames, annotations, previous_cell = [], [], 0
    for index, row in enumerate(records):
        root, info = row["root_state"], row.get("corridor", {})
        if environment_mode:
            inside = memberships[index]
            cell_id = inside[0] if inside else None
            feet = np.asarray(row.get("foot_xyz_m", []), dtype=float)
            foot_distances = np.asarray(info.get("foot_support_margins_m", []), dtype=float)
            distance = info.get("root_slack_m")
            expected_margin = margin
            if stair_margin != margin:
                waypoint = row.get("waypoint_index")
                points = task["route"]["waypoints"]
                if type(waypoint) is not int or not 0 <= waypoint <= len(points):
                    raise ValueError(f"Invalid waypoint at state {index}")
                if stair_segment(points, waypoint, info.get("landing_crossing", False)) is not None:
                    expected_margin = stair_margin
            if (info.get("inside") is not bool(inside) or info.get("cell_id") != cell_id
                    or info.get("containing_cell_ids") != inside or info.get("status") != "ok"
                    or info.get("edge_margin_m") != expected_margin
                    or not isinstance(distance, (int, float)) or not math.isfinite(distance)
                    or feet.shape != (4, 3) or foot_distances.shape != (4,)
                    or not np.isfinite(feet).all() or not np.isfinite(foot_distances).all()):
                raise ValueError(f"Invalid measured environment/foot state {index}")
        else:
            cell_index = info.get("cell_index", -1)
            if not previous_cell <= cell_index < len(cells) or info.get("cell_id") != cells[cell_index]["id"]:
                raise ValueError("Invalid ordered 3-D corridor progress")
            if cell_index > previous_cell and len(locate(cells[previous_cell:cell_index+1], root[:3])) != cell_index-previous_cell+1:
                raise ValueError("Corridor advanced without a measured overlap")
            previous_cell = cell_index
            guards = cells[max(0,cell_index-1):min(len(cells),cell_index+2)]
            inside = locate(guards, root[:3])
            if not inside or info.get("inside") is not True or info.get("status") not in ("ok", "braking_fallback"):
                raise ValueError(f"Measured root outside the corridor at state {index}")
            cell_id = cells[cell_index]["id"]
            distance = max(slack(cell,root[:3]) for cell in guards)
        if row.get("failure_reason") or row.get("base_contact_force_n", 0) > 1.:
            raise ValueError("Failed robot state in a successful recording")
        if len(row["joint_pos"]) != 12 or len(row["joint_vel"]) != 12 or len(row["command"]) != 3:
            raise ValueError("Invalid controller/state interface dimensions")
        if abs(row["command"][1]) > 1e-9:
            raise ValueError("This Go2 policy requires vy=0")
        if index < len(records)-1 and (row.get("joint_action") is None or len(row["joint_action"]) != 12):
            raise ValueError("Missing actual policy joint action")
        if abs(row["time_s"] - index * metadata["control_dt"]) > 1e-5:
            raise ValueError("Control timestamps are not aligned")
        annotations.append({"state_index": index, "time_s": row["time_s"], "cell_id": cell_id,
                            "containing_cell_ids": inside, "root_xyz_m": root[:3],
                            "minimum_boundary_distance_m": distance,
                            "command_modified": info.get("filtered", False)})
        if "rgb" not in row:
            continue
        rgb = local_file(directory, row["rgb"])
        with Image.open(rgb) as im:
            if im.format != "PNG" or im.mode != "RGB" or list(im.size) != metadata["camera_resolution"]:
                raise ValueError("Unexpected physics RGB image format")
            im.verify()
        if require_depth and "depth" not in row:
            raise ValueError("Missing synchronized depth; old RGB-only recordings need a new collection")
        pose = row.get("camera_pose", {})
        quat = np.array(pose.get("orientation_wxyz", []), dtype=float)
        pos = np.array(pose.get("position_m", []), dtype=float)
        intrinsic = np.array(row.get("camera_intrinsics", []), dtype=float)
        if (quat.shape != (4,) or pos.shape != (3,) or intrinsic.shape != (3,3)
                or not all(np.isfinite(a).all() for a in (quat,pos,intrinsic))
                or abs(np.linalg.norm(quat)-1) > 1e-5):
            raise ValueError("Missing or invalid measured camera calibration")
        # The bridge mounts RGB-D at base [0.1,0,0.5]. Detect a stale camera
        # buffer independently of timestamps, including the final off-cycle frame.
        mount_error=float(np.linalg.norm(position_in_root(root, pos)-camera_mount))
        if mount_error > .005:
            raise ValueError(f"Camera buffer not synchronized to body state: {mount_error:.4f} m")
        frame = {"frame_index": len(frames), "state_index": index, "time_s": row["time_s"],
                 "body_state": root[:3] + [yaw(root[3:7])], "camera_pose": pose,
                 "camera_intrinsics": row["camera_intrinsics"], "rgb": row["rgb"],
                 "rgb_sha256": file_hash(rgb), "cell_id": cell_id,
                 "containing_cell_ids": inside, "command_body_vx_vy_yaw_rate": row["command"],
                 "terminal": index == len(records)-1}
        if "depth" in row:
            depth_file = local_file(directory, row["depth"])
            depth = np.load(depth_file, allow_pickle=False)
            width, height = metadata["camera_resolution"]
            if (depth.shape != (height,width) or depth.dtype != np.float32
                    or not np.isfinite(depth).all() or np.any(depth<0) or np.any(depth>20)):
                raise ValueError("Invalid metric depth buffer")
            frame.update(depth=row["depth"], depth_sha256=file_hash(depth_file))
        frames.append(frame)
    if not frames or not frames[-1]["terminal"] or (not environment_mode and previous_cell != len(cells)-1):
        raise ValueError("Physical recording lacks a terminal image/final cell")
    for frame, next_frame in zip(frames, frames[1:]):
        frame["control_state_range_to_next"] = [frame["state_index"], next_frame["state_index"]]
    frames[-1]["control_state_range_to_next"] = None
    goal = task["route"].get("goal_region")
    if goal and not all(lo <= p <= hi for lo,p,hi in zip(goal["min"],records[-1]["root_state"][:3],goal["max"])):
        raise ValueError("Successful episode has not reached its task goal region")
    if environment_mode and not goal:
        target, root = task["route"]["waypoints"][-1], records[-1]["root_state"]
        if (math.dist(root[:2], target[:2]) >= .121
                or abs(root[2] - task["route"]["root_clearance_m"] - target[2]) >= .221):
            raise ValueError("Successful episode did not reach the sampled XYZ goal")
    goal_yaw = task["route"].get("goal_yaw_rad")
    if goal_yaw is not None and abs(wrap(yaw(records[-1]["root_state"][3:7]) - goal_yaw)) > GOAL_YAW_TOLERANCE_RAD:
        raise ValueError("Successful episode did not face its requested goal")
    rule = task["route"].get("goal_visibility")
    if rule:
        terminal = records[-1]
        visibility = terminal.get("goal_visibility", {})
        mask = local_file(directory, terminal["goal_mask"])
        with Image.open(mask) as image:
            count = int(np.count_nonzero(np.asarray(image)))
            if (image.mode != "L" or list(image.size) != metadata["camera_resolution"]
                    or count != visibility.get("visible_pixels") or count < rule["min_pixels"]
                    or visibility.get("target_visible") is not True
                    or visibility != metadata.get("goal_visibility")):
                raise ValueError("Terminal observation does not show the specified goal")
        frames[-1].update(goal_visibility=visibility, goal_mask=terminal["goal_mask"],
                          goal_mask_sha256=file_hash(mask))
    passage = task["route"].get("overhead_passage")
    if passage is not None:
        for frame in (frames[0], frames[-1]):
            depth = np.load(local_file(directory, frame["depth"]), allow_pickle=False)
            measured = depth[depth > 0]
            if len(measured) < depth.size // 3 or np.median(measured) <= .12:
                raise ValueError("Crouch RGB-D start or exit frame is occluded at the camera")
        frames[-1]["overhead_passage"] = validate_measured_passage(passage, metadata, records)
    return metadata, records, frames, annotations


def validate_measured_passage(passage, metadata, records):
    """Read-only checks for archived under-table evidence, never used to control Go2."""
    if metadata.get("controller_kind") != "walk_these_ways_go2":
        raise ValueError("Unknown archived passage recording format")
    if metadata["route"].get("overhead_passage") != passage:
        raise ValueError("Physical rollout has a different overhead passage")
    contacts = metadata.get("overhead_contact_report", {})
    if (contacts.get("target_path") != "/World/Building" + passage["prim_path"].removeprefix("/World")
            or contacts.get("robot_environment_contact_updates", 0) <= 0
            or contacts.get("target_contact_steps") != 0 or contacts.get("max_target_contact_force_n", math.inf) > .1
            or not contacts.get("watched_robot_bodies") or not contacts.get("target_colliders")):
        raise ValueError("No live no-contact verification for the overhead obstacle")
    positions = np.array([row["root_state"][:3] for row in records])
    lower = np.array(passage["lower_xyz_m"])
    upper = np.array(passage["upper_xyz_m"])
    axis, direction = passage["axis"], passage["direction"]
    near, far = (lower[axis], upper[axis]) if direction == 1 else (upper[axis], lower[axis])
    clearance = passage["required_exit_clearance_m"]
    if direction * (near - positions[0, axis]) < clearance or direction * (positions[-1, axis] - far) < clearance:
        raise ValueError("Go2 did not start outside and fully exit the overhead obstacle")
    under = np.all((positions[:, :2] >= lower[:2]) & (positions[:, :2] <= upper[:2]), axis=1)
    indices = np.flatnonzero(under)
    if len(indices) < 3 or np.ptp(positions[under, axis]) < .65 * (upper[axis] - lower[axis]):
        raise ValueError("Measured trajectory did not cross beneath the required obstacle")
    if ("environment_corridor" not in metadata
            and positions[under, 2].max() > passage["max_root_z_under_m"] + 1e-6):
        raise ValueError("Go2 rose above its certified low posture beneath the obstacle")
    if any(len(records[i].get("wtw_behavior_command", [])) != 15 for i in indices if i < len(records) - 1):
        raise ValueError("Under-obstacle states lack their executed gait and posture commands")
    return {"prim_path": passage["prim_path"], "under_state_count": len(indices),
            "entry_state_index": int(indices[0]), "exit_state_index": int(indices[-1]),
            "root_height_min_m": float(positions[under, 2].min() - passage["floor_z_m"]),
            "root_height_max_m": float(positions[under, 2].max() - passage["floor_z_m"]),
            "minimum_overhead_clearance_m": passage["proxy_clearance_above_m"],
            "max_target_contact_force_n": contacts["max_target_contact_force_n"]}


def load_observations(directory):
    base = Path(directory).resolve()
    metadata = verify_identity(read(base / "metadata.json"), OBS_SCHEMA)
    if metadata.get("status") != "complete":
        raise ValueError("Observations are incomplete")
    # Source hashes record the controller version used during collection.
    # Completed observations remain readable when source code is subsequently
    # updated; collection itself verifies those hashes before sealing.
    source_root = Path(__file__).resolve().parents[1]
    verify_files({path: digest for path, digest in metadata["input_sha256"].items()
                  if not (Path(path).suffix == ".py" and Path(path).resolve().is_relative_to(source_root))})
    for item in metadata["episodes"]:
        if item["status"] == "success":
            verify_files({str(local_file(base,name)): sha for name,sha in item["output_sha256"].items()})
    return base, metadata


def collect(tasks, output, *, episode_ids=None, headless=True, gpu=0, skip_failed=False, retry_ascent=False, session=None, timeout=900):
    tasks_base, report, episodes = load_tasks(tasks)
    if episode_ids:
        if set(episode_ids) - {item["episode_id"] for item in episodes}:
            raise ValueError("Unknown requested physical episode ID")
        episodes = [item for item in episodes if item["episode_id"] in episode_ids]
    if report.get("planning_only") or "wtw_profile" in report.get("locomotion", {}):
        raise ValueError("This plan cannot be collected with the standing Go2 policy")
    for task in episodes:
        if task.get("planning_only") or task.get("task") == "under_table":
            raise ValueError("Under-table routes are for geometric planning only")
        validate_route(task["route"])
    output = Path(output).resolve(); output.mkdir(parents=True,exist_ok=False)
    (output / "episodes").mkdir(); (output / "logs").mkdir(); (output / "configs").mkdir()
    project = Path(__file__).resolve().parents[3]
    locomotion = report["locomotion"]
    sim_python = Path(locomotion["python"]).expanduser().absolute()
    if not sim_python.is_file():
        raise ValueError("Configured Isaac Lab Python is missing")
    policy = Path(locomotion["policy"]).expanduser().resolve()
    if not policy.is_file():
        raise ValueError("Existing NaVILA-Bench policy is missing; no weights are downloaded")
    code_paths = sorted((project / "legoscene/navigation/locomotion").glob("*.py"))
    code_paths.append(project / "legoscene/navigation/spatial/environment.py")
    inputs = {str(tasks_base/"sampling_report.json"):file_hash(tasks_base/"sampling_report.json"),
              str(tasks_base/"episodes.jsonl"):file_hash(tasks_base/"episodes.jsonl"),
              str(policy):file_hash(policy), **{str(p):file_hash(p) for p in code_paths}}
    metadata = {"schema_version":OBS_SCHEMA, "status":"running", "tasks_identity":report["identity"],
                "scene_id":report["scene_id"], "episodes":[], "input_sha256":inputs,
                "observation_source":"new_physics_rollout", "frame_count":0,
                "depth":{"type":"distance_to_image_plane","unit":"meter","invalid_value":0}}
    write(output/"metadata.json",metadata)
    env=dict(os.environ, PYTHONPATH=str(project) + os.pathsep + os.environ.get("PYTHONPATH",""),
             OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    # Isaac's USD runtime supports logical cuda:0. Isolate the selected
    # physical GPU while retaining its identity for idle-resource checks.
    uuid = subprocess.check_output(["nvidia-smi", f"--id={gpu}", "--query-gpu=uuid",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    env.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    for task in episodes:
        episode_id=task["episode_id"]
        route=output/"configs"/(episode_id+".route.json")
        environment_mode = "environment_corridor" in task
        spec_name = "environment_corridor" if environment_mode else "corridor"
        corridor=output/"configs"/(episode_id+"."+spec_name+".json")
        write(route,task["route"]); write(corridor,task[spec_name])
        destination=output/"episodes"/episode_id
        command=[str(sim_python),"-m","legoscene.navigation.locomotion.run","--mode","collect",
                 "--scene",task["scene_usd"],"--route",str(route),
                 "--environment" if environment_mode else "--corridor", str(corridor),
                 "--policy",str(policy),"--bench-root",locomotion["bench_root"],
                 "--isaaclab-root",locomotion["isaaclab_root"],"--gpu","0","--physical-gpu",str(gpu),
                 "--seconds",str(task["max_seconds"]),"--forward-speed",str(task["forward_speed_m_s"]),
                 "--action-clip",str(locomotion.get("action_clip",3)),"--output",str(destination)]
        if environment_mode and "scene_layers_sha256" not in task[spec_name]:
            layers = output/"configs"/(episode_id+".scene_layers.json")
            write(layers, task["corridor"]["scene_layers_sha256"])
            command.extend(["--environment-scene-layers", str(layers)])
        if retry_ascent:
            if len(episodes) != 1 or task["task"] != "upstairs":
                raise ValueError("Expected one upstairs retry")
            command.append("--retry-ascent")
        if headless: command.append("--headless")
        if locomotion.get("robot_usd"): command.extend(["--robot-usd",locomotion["robot_usd"]])
        # No --allow-shared-gpu: the validated bridge checks twice before startup.
        preflight=subprocess.run(command,cwd=project,env=env,capture_output=True,text=True)
        (output/"logs"/(episode_id+".preflight.log")).write_text(preflight.stdout+preflight.stderr)
        if preflight.returncode:
            metadata["status"]="failed"; metadata["error"]="Preflight failed; inspect logs"
            write(output/"metadata.json",seal(metadata))
            raise ValueError("Go2 preflight failed")
        write(output/"logs"/(episode_id+".command.json"),
              command+["--run"]+(["--stop-on-recovery"] if session is not None else []))
        print(f"[Physics] Collecting {episode_id}; log: {output/'logs'/(episode_id+'.log')}",flush=True)
        try:
            with (output/"logs"/(episode_id+".log")).open("x") as log:
                if session is None:
                    code=subprocess.run(command+["--run"],cwd=project,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
                else:
                    code=session.render(command+["--run"],project,env,log,timeout)
            if code or not (destination/"episode.json").is_file():
                raise ValueError(f"Isaac exited {code} or produced no episode")
            write(destination/(spec_name+".json"),task[spec_name])
            meta,records,frames,annotations=validate_recording(destination,task)
            write_lines(destination/"frames.jsonl",frames)
            write_lines(destination/"state_annotations.jsonl",annotations)
            paths=[destination/name for name in ("episode.json","steps.jsonl","frames.jsonl",
                                                "state_annotations.jsonl",spec_name+".json")]
            if "goal_mask" in frames[-1]:
                paths.append(local_file(destination, frames[-1]["goal_mask"]))
            metadata["episodes"].append({"episode_id":episode_id,"status":"success", "task":task["task"],
                                         "directory":str(destination.relative_to(output)),"frame_count":len(frames),
                                         "state_count":len(records),"duration_s":records[-1]["time_s"],
                                         "command_modified_states":sum(a["command_modified"] for a in annotations),
                                         "environment_uncovered_states":sum(not a["containing_cell_ids"] for a in annotations)
                                         if environment_mode else None,
                                         "robot_traversal_verified":True,
                                         "output_sha256":{str(p.relative_to(output)):file_hash(p) for p in paths}})
            metadata["frame_count"]+=len(frames)
        except BaseException as error:
            metadata["episodes"].append({"episode_id":episode_id,"status":"failed","error":str(error)})
            episode_metadata = destination / "episode.json"
            if (skip_failed and isinstance(error, ValueError) and episode_metadata.is_file()
                    and read(episode_metadata).get("status") in {"corridor_violation", "fallen", "stuck", "timeout", "goal_not_visible", "obstacle_contact", "posture_failed"}):
                write(output / "metadata.json", metadata)
                print(f"[Physics] {episode_id} rejected, continuing with the next task: {error}", flush=True)
                continue
            metadata["status"]="failed";write(output/"metadata.json",seal(metadata))
            raise
        write(output/"metadata.json",metadata)
    verify_files(inputs)
    if not any(item["status"] == "success" for item in metadata["episodes"]):
        metadata["status"] = "failed"
        write(output / "metadata.json", seal(metadata))
        raise ValueError("No physical rollouts reached their goals")
    metadata["status"]="complete"; metadata=seal(metadata)
    write(output/"metadata.json",metadata)
    return metadata
