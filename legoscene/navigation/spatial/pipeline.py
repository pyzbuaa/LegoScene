"""Multilevel map -> tasks -> physics observations -> short instructions.

Build a support graph from USD collision surfaces or load existing certified route seeds.
"""
import copy
import math
from pathlib import Path

import numpy as np

from .geometry import build_graph, certify_seed, locate, shortest_cell_path
from .io import file_hash, identity, local_file, read, read_lines, safe_id, seal, verify_files, verify_identity, write, write_lines
from ..locomotion.corridor import geometry_digest, load_corridor
from ..locomotion.run import validate_route

MAP_SCHEMA = "legoscene.navigation_map.3d.v1"
TASK_SCHEMA = "legoscene.navigation_tasks.3d.v1"
OBS_SCHEMA = "legoscene.navigation_observations.3d.v1"
INST_SCHEMA = "legoscene.navigation_instructions.3d.v1"


def configured_path(config_path, name):
    path = Path(name).expanduser()
    return (path if path.is_absolute() else config_path.parent / path).resolve()


def load_map(directory):
    base = Path(directory).resolve()
    metadata = verify_identity(read(base / "metadata.json"), MAP_SCHEMA)
    verify_files(metadata["input_sha256"])
    verify_files({str(local_file(base, name)): sha for name, sha in metadata["output_sha256"].items()})
    return base, metadata


def build(config_path, output):
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    config = read(config_path)
    if config.get("schema_version") == "legoscene.navigation_config.3d.surface.v1":
        from .surface_pipeline import build_surface
        return build_surface(config_path, output, config)
    if config.get("schema_version") != "legoscene.navigation_config.3d.v1":
        raise ValueError("Expected a navigation_config.3d.v1 configuration")
    scene = configured_path(config_path, config["scene_usd"])
    levels={}
    for level in config["levels"]:
        floor,elevation=level["floor_index"],level["ground_elevation_m"]
        if type(floor) is not int or floor in levels or not isinstance(elevation,(int,float)) or not math.isfinite(elevation):
            raise ValueError("Levels need unique integer indices and finite elevations")
        levels[floor]=elevation
    routes, inputs, seen = [], {str(config_path): file_hash(config_path)}, set()
    for entry in config["routes"]:
        name = safe_id(entry["id"])
        if name in seen:
            raise ValueError("Duplicate route ID")
        seen.add(name)
        route_path = configured_path(config_path, entry["route"])
        route = validate_route(read(route_path))
        if ("corridor" in entry) == ("cells" in entry):
            raise ValueError("Provide exactly one of an existing corridor or new cells JSON")
        if "corridor" in entry:
            corridor_path = configured_path(config_path, entry["corridor"])
            spec = load_corridor(corridor_path, scene=scene, route=route)
        else:
            corridor_path = configured_path(config_path, entry["cells"])
            spec = certify_seed(scene,route,read(corridor_path),task=entry["task"])
        graph = build_graph(spec["cells"])
        path = shortest_cell_path(graph, spec["cells"][0]["id"], spec["cells"][-1]["id"])
        source_floor, target_floor = entry["start_floor"], entry["goal_floor"]
        if (type(source_floor) is not int or type(target_floor) is not int or source_floor not in levels or target_floor not in levels
                or abs(route["waypoints"][0][2]-levels[source_floor])>.15
                or abs(route["waypoints"][-1][2]-levels[target_floor])>.15):
            raise ValueError("Route endpoints must match declared floor elevations")
        task = entry["task"]
        if task not in ("flat", "upstairs", "downstairs"):
            raise ValueError("Supported tasks are flat, upstairs and downstairs")
        dz = route["waypoints"][-1][2] - route["waypoints"][0][2]
        if ((task == "upstairs" and (dz <= .1 or target_floor <= source_floor)) or
                (task == "downstairs" and (dz >= -.1 or target_floor >= source_floor)) or
                (task == "flat" and (abs(dz) > .1 or target_floor != source_floor))):
            raise ValueError("Route elevation/floor transition does not match task")
        if not locate(spec["cells"], [*route["waypoints"][-1][:2], route["waypoints"][-1][2] + route["root_clearance_m"]]):
            raise ValueError("Route endpoint is outside its 3-D corridor")
        speed, seconds = float(entry.get("forward_speed_m_s", .4)), float(entry.get("max_seconds", 180))
        if not 0 < speed <= 1 or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid collection speed/duration")
        routes.append({"id": name, "task": task, "start_floor": source_floor, "goal_floor": target_floor,
                       "route": route, "corridor": spec, "graph": graph, "planned_cell_path": path,
                       "forward_speed_m_s": speed, "max_seconds": seconds,
                       "expert_seed_route": True, "robot_traversal_verified": False,
                       "graph_path_role":"3-D connectivity; controller follows supplied ground waypoints and ordered cells"})
        inputs.update({str(route_path): file_hash(route_path), str(corridor_path): file_hash(corridor_path),
                       **dict(spec["scene_layers_sha256"])})
    if not routes:
        raise ValueError("At least one certified corridor seed is required")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "routes.json", routes)
    metadata = seal({"schema_version": MAP_SCHEMA, "scene_usd": str(scene),
                     "scene_id": config["scene_id"], "levels": config["levels"],
                     "representation": "3-D overlapping convex root volumes and overlap portals",
                     "coordinates": "world XYZ metres, Z up; routes use ground Z; corridors use body-root Z",
                     "locomotion": config["locomotion"], "route_count": len(routes),
                     "input_sha256": inputs, "output_sha256": {"routes.json": file_hash(output / "routes.json")},
                     "limitations": "Explicit corridor/route seeds; no automatic stair discovery or articulated collision proof"})
    write(output / "metadata.json", metadata)
    return metadata


def sample(navigation, output, config_path=None):
    base, nav = load_map(navigation)
    if nav.get("planner") == "usd_xyz_support_graph":
        from .surface_pipeline import sample_surface
        return sample_surface(base, nav, output, config_path)
    config = read(config_path) if config_path else {}
    count = config.get("episodes_per_route", 1)
    jitter = float(config.get("start_jitter_xy_m", 0))
    if type(count) is not int or count < 1 or not math.isfinite(jitter) or not 0 <= jitter <= .05:
        raise ValueError("episodes_per_route >=1 and start_jitter_xy_m in [0,.05] required")
    if count > 1 and jitter == 0:
        raise ValueError("Repeated tasks need nonzero start jitter; identical paths are not diverse samples")
    rng = np.random.default_rng(config.get("seed", 0))
    selected = config.get("route_ids")
    entries = read(base / "routes.json")
    if selected and set(selected) - {entry["id"] for entry in entries}:
        raise ValueError("Unknown selected route ID")
    episodes = []
    for entry in entries:
        if selected and entry["id"] not in selected:
            continue
        for number in range(count):
            item = copy.deepcopy(entry)
            item["episode_id"] = f"{entry['id']}_{number:04d}"
            item["route_id"] = entry["id"]
            route, corridor = item["route"], item["corridor"]
            if jitter:
                for _ in range(100):
                    start = np.array(entry["route"]["waypoints"][0], dtype=float)
                    start[:2] += rng.uniform(-jitter, jitter, size=2)
                    root = start.copy(); root[2] += route["root_clearance_m"]
                    if corridor["cells"][0]["id"] in locate(corridor["cells"][:1], root):
                        route["waypoints"][0] = start.tolist()
                        break
                else:
                    raise ValueError("Could not sample a start inside the first convex volume")
                # Geometry is unchanged; only its route binding is updated.
                import hashlib, json
                corridor["route_waypoints_sha256"] = hashlib.sha256(json.dumps(route["waypoints"], sort_keys=True).encode()).hexdigest()
                if geometry_digest(corridor) != corridor["static_geometry_check"]["corridor_geometry_sha256"]:
                    raise ValueError("Start sampling changed certified geometry")
            item.update(scene_usd=nav["scene_usd"], scene_id=nav["scene_id"],
                        source_navigation_identity=nav["identity"], robot_traversal_verified=False)
            episodes.append(item)
    if not episodes:
        raise ValueError("No selected tasks")
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=False)
    write_lines(output / "episodes.jsonl", episodes)
    inputs = {str(base / "metadata.json"): file_hash(base / "metadata.json"),
              **{str(base / name): sha for name, sha in nav["output_sha256"].items()}, **nav["input_sha256"]}
    if config_path:
        inputs[str(Path(config_path).resolve())] = file_hash(config_path)
    report = seal({"schema_version": TASK_SCHEMA, "navigation_directory": str(base),
                   "scene_id": nav["scene_id"], "locomotion": nav["locomotion"], "levels": nav["levels"],
                   "config": config, "accepted_episodes": len(episodes), "robot_traversal_verified": False,
                   "input_sha256": inputs, "episodes_sha256": file_hash(output / "episodes.jsonl")})
    write(output / "sampling_report.json", report)
    return report


def load_tasks(directory):
    base = Path(directory).resolve()
    report = verify_identity(read(base / "sampling_report.json"), TASK_SCHEMA)
    verify_files(report["input_sha256"])
    if file_hash(base / "episodes.jsonl") != report["episodes_sha256"]:
        raise ValueError("Tasks changed after sampling")
    if ("planning_paths_sha256" in report
            and file_hash(base / "planning_paths.jsonl") != report["planning_paths_sha256"]):
        raise ValueError("Geometric reference paths changed after sampling")
    episodes = read_lines(base / "episodes.jsonl")
    ids = [safe_id(item["episode_id"]) for item in episodes]
    if len(set(ids)) != len(ids) or len(ids) != report["accepted_episodes"]:
        raise ValueError("Duplicate task IDs or incorrect task count")
    for episode in episodes:
        if ("environment_corridor" in episode or report.get("sampling_corridor") == "environment_corridor"
                or report.get("training_corridor") in ("environment_corridor", "navigation_corridor")):
            from .environment import route_digest, validate_environment

            if "environment_corridor" not in episode:
                raise ValueError("Missing environment corridor")
            env = validate_environment(episode["environment_corridor"])
            seed = (episode.get("navigation_source") or {}).get(
                "corridor_ground_path_xyz_m", episode["route"]["waypoints"])
            if (env["ground_path_sha256"] != identity(np.asarray(seed, float).tolist())
                    or env["route_waypoints_sha256"] != route_digest(episode["route"]["waypoints"])):
                raise ValueError("Environment geometry is bound to another scene or ground path")
            if "corridor" in episode:
                if any(env[key] != episode["corridor"][key]
                       for key in ("scene_composition_sha256", "route_waypoints_sha256")):
                    raise ValueError("Archived corridor geometry has different scene or route bindings")
            elif (str(Path(episode["scene_usd"]).resolve()) not in
                  dict(env.get("scene_layers_sha256", []))):
                raise ValueError("Environment geometry is missing its scene manifest")
    return base, report, episodes


def instructions(tasks, observations, output, language="en"):
    from .physics import load_observations
    from .route_language import recorded_instructions
    from .quality import assess_observation
    task_base, task_report, episodes = load_tasks(tasks)
    obs_base, obs = load_observations(observations)
    if obs["tasks_identity"] != task_report["identity"]:
        raise ValueError("Instructions and observations refer to different tasks")
    eligible = {item["episode_id"]: item for item in obs["episodes"] if item["status"] == "success"}
    phrases = {"en": {"under_table": "Walk under the table.", "flat": "Walk on level ground.", "upstairs": "Go upstairs.", "downstairs": "Go downstairs."},
               "zh": {"under_table": "从桌子下面穿过去。", "flat": "在平地行走。", "upstairs": "上楼。", "downstairs": "下楼。"}}
    records, quality = [], {}
    for item in episodes:
        if item["episode_id"] not in eligible:
            continue
        eid = item["episode_id"]
        quality[eid] = assess_observation(item, obs_base, eligible[eid])
        if not quality[eid]["accepted"]:
            continue
        source = item.get("navigation_source", {})
        provided = source.get("provided_instruction")
        if "collection_profile" in item:
            directory = local_file(obs_base, eligible[item["episode_id"]]["directory"])
            records.append(recorded_instructions(item, read_lines(directory / "steps.jsonl"), language))
            continue
        if provided:
            records.append({"episode_id": item["episode_id"], "instruction": provided,
                            "language": language, "task": item["task"], "start_floor": item["start_floor"],
                            "goal_floor": item["goal_floor"], "method": "provided_instruction"})
            continue
        sampled = source.get("instruction", {})
        method = "short_task_template_no_LLM"
        if sampled:
            method = "relational_object_goal_template" if source.get("goal") else "native_goal_category_template"
        records.append({"episode_id": item["episode_id"], "instruction": sampled.get(language, phrases[language][item["task"]]),
                        "language": language, "task": item["task"], "start_floor": item["start_floor"],
                        "goal_floor": item["goal_floor"],
                        "method": method})
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write(output / "trajectory_quality.json", quality)
    if not records:
        raise ValueError("No eligible demonstrations. See trajectory_quality.json")
    write_lines(output / "instructions.jsonl", records)
    report = seal({"schema_version": INST_SCHEMA, "tasks_identity": task_report["identity"],
                   "observations_identity": obs["identity"], "language": language, "episode_count": len(records),
                   "input_sha256": {str(task_base / "sampling_report.json"): file_hash(task_base / "sampling_report.json"),
                                    str(obs_base / "metadata.json"): file_hash(obs_base / "metadata.json")},
                   "quality_sha256": file_hash(output / "trajectory_quality.json"),
                   "instructions_sha256": file_hash(output / "instructions.jsonl")})
    write(output / "generation_report.json", report)
    return report
