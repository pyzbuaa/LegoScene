"""Convert LegoScene's sampled paths and floor maps into Go2 collection tasks."""
from pathlib import Path
import math

import numpy as np

from ..action_planner import ActionPlannerConfig
from ..config import NavigationConfig
from ..locomotion.build_corridor import collision_geometry
from ..locomotion.corridor import contains, load_corridor, scene_layers
from ..locomotion.run import validate_route
from ..observations import validate_episode
from ..sampling import load_sampling_inputs
from .auto_floor import lift_floor_episode
from .auto_stairs import sample_stair_route
from .geometry import build_graph, certify_seed, shortest_cell_path
from .io import file_hash, identity, read, read_lines, safe_id, seal, verify_files, write, write_lines
from .pipeline import TASK_SCHEMA, configured_path


def load_native_tasks(directory, floor_map):
    directory = Path(directory).resolve()
    report_path, episodes_path = directory / "sampling_report.json", directory / "episodes.jsonl"
    report = read(report_path)
    if report.get("schema_version") != "legoscene.navigation_tasks.v2":
        raise ValueError("Expected the original LegoScene sample_navigation.py task format")
    nav = floor_map(report["navigation_directory"])
    metadata = nav["metadata"]
    if NavigationConfig.model_validate(report["agent_config"]).identity() != metadata["config_sha256"]:
        raise ValueError("Native task agent differs from the checked floor-map agent")
    if any(report["input_sha256"].get(path) != digest for path, digest in nav["input_sha256"].items()):
        raise ValueError("Native tasks refer to a different floor-map revision")
    verify_files({path: digest.removeprefix("sha256:") for path, digest in report["input_sha256"].items()})
    episodes = read_lines(episodes_path)
    if len(episodes) != report["accepted_episodes"] or len({ep["episode_id"] for ep in episodes}) != len(episodes):
        raise ValueError("Native task count or episode IDs differ from the report")
    planner = ActionPlannerConfig.model_validate(report["config"]["planner"])
    for episode in episodes:
        validate_episode(episode, metadata, planner)
    target_path = directory / "targets.json"
    categories = {item["instance_id"]: item.get("category") for item in read(target_path)}
    inputs = {**report["input_sha256"], **{str(p): file_hash(p) for p in (report_path, episodes_path, target_path)}}
    return episodes, categories, inputs


def native_instruction(category):
    name = str(category or "").replace("_", " ").strip()
    if name and name != "unknown":
        return f"Go to the {name}.", f"走到{name}旁边。"
    return "Navigate to the sampled goal.", "走到指定位置。"


def sample_automatic(config_path, output, *, native_tasks=(), floor_maps=(), stairs=()):
    from pxr import Usd, UsdGeom

    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    config = read(config_path)
    if config.get("schema_version") != "legoscene.navigation_config.3d.v1":
        raise ValueError("Expected a LegoScene 3-D scene configuration")
    scene = configured_path(config_path, config["scene_usd"])
    stage = Usd.Stage.Open(str(scene))
    if not stage or not stage.GetDefaultPrim():
        raise ValueError("The prepared USD needs a default prim")
    if not stage.GetDefaultPrim().GetChild("RaycastMesh").IsA(UsdGeom.Mesh):
        raise ValueError("Prepare the scene for the Go2 RaycastMesh before building native floor maps")
    scene_id = safe_id(config["scene_id"])
    levels = {level["floor_index"]: level["ground_elevation_m"] for level in config["levels"]}
    if len(levels) != len(config["levels"]):
        raise ValueError("Duplicate declared floor")
    inputs = {str(config_path): file_hash(config_path)}
    layers = scene_layers(scene)
    inputs.update(dict(layers))
    objects, _ = collision_geometry(scene)
    if not objects:
        raise ValueError("The physical scene contains no enabled collision geometry")
    nav_cache = {}
    declared_maps = {}
    settings = config.get("automatic", {})

    def remember(values):
        normalized = {path: digest.removeprefix("sha256:") for path, digest in values.items()}
        for path, digest in normalized.items():
            if path in inputs and inputs[path] != digest:
                raise ValueError(f"Conflicting input versions: {path}")
        inputs.update(normalized)

    def floor_map(directory):
        path = Path(directory).resolve()
        if path not in nav_cache:
            nav = load_sampling_inputs(path)
            meta = nav["metadata"]
            floor = meta["floor_index"]
            if Path(meta["scene_usd"]).resolve() != scene:
                raise ValueError("Native floor map and physical collector must use the same prepared scene USD")
            if floor not in levels or not math.isclose(meta["elevation_m"], levels[floor], abs_tol=.005):
                raise ValueError("Floor-map elevation differs from the 3-D scene configuration")
            remember(nav["input_sha256"])
            nav_cache[path] = nav
        return nav_cache[path]

    for directory in floor_maps:
        nav = floor_map(directory)
        floor = nav["metadata"]["floor_index"]
        if floor in declared_maps:
            raise ValueError(f"Multiple maps supplied for floor {floor}")
        declared_maps[floor] = nav

    episodes, rejected = [], []

    def add(episode_id, kind, route, cells, start_floor, goal_floor, source, speed, seconds, proxy):
        validate_route(route)
        if not 0 < speed <= 1 or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Invalid rollout speed or duration")
        spec = certify_seed(scene, route, cells, task=kind, collision_objects=objects, layer_hashes=layers,
                            body_half_extent_m=proxy[0], clearance_m=proxy[1])
        end = np.array(route["waypoints"][-1]) + [0, 0, route["root_clearance_m"]]
        if not contains(cells[-1], end):
            raise ValueError("Sampled endpoint is outside the last convex volume")
        graph = build_graph(cells)
        path = shortest_cell_path(graph, cells[0]["id"], cells[-1]["id"])
        episodes.append({"id": episode_id, "task": kind, "episode_id": episode_id, "route_id": episode_id,
                         "scene_usd": str(scene), "scene_id": scene_id, "start_floor": start_floor,
                         "goal_floor": goal_floor, "route": route, "corridor": spec, "graph": graph,
                         "planned_cell_path": [cell["id"] for cell in cells], "graph_shortest_cell_path": path,
                         "forward_speed_m_s": speed, "max_seconds": seconds,
                         "expert_seed_route": False, "robot_traversal_verified": False,
                         "navigation_source": source})

    seen = set()
    flat_settings = settings.get("flat", {})
    fit_options = flat_settings.get("corridor", {})
    if set(fit_options) - {"half_width_m", "min_half_width_m", "end_pad_m"}:
        raise ValueError("Flat corridor options can configure width and padding, not the Go2 body envelope")
    for directory in native_tasks:
        candidates, categories, native_inputs = load_native_tasks(directory, floor_map)
        remember(native_inputs)
        for episode in candidates:
            name = safe_id(episode["episode_id"])
            if name in seen:
                raise ValueError(f"Repeated source episode: {name}")
            seen.add(name)
            floor = episode["floor_index"]
            category = categories.get(episode.get("target_instance_id"))
            text_en, text_zh = native_instruction(category)
            try:
                route, cells = lift_floor_episode(episode, objects, **fit_options)
                route["instruction"] = text_en
                source = {"sampler": "legoscene_native_object_goal_action_astar", "native_episode_id": name,
                          "reference_states": episode["reference_states"], "actions": episode["actions"],
                          "goal_id": episode.get("goal_id"), "target_prim_path": episode.get("target_prim_path"),
                          "target_category": category, "relational_goal": episode.get("relational_goal"),
                          "instruction": {"en": text_en, "zh": text_zh},
                          "nominal_goal_yaw_is_reference_only": True}
                add(name, "flat", route, cells, floor, floor, source,
                    float(flat_settings.get("forward_speed_m_s", .35)), float(flat_settings.get("max_seconds", 120)),
                    ((.32, .32, .10), .03))
            except ValueError as error:
                rejected.append({"episode_id": name, "reason": str(error)})

    connectors = {entry["id"]: entry for entry in config.get("routes", [])}
    if len(set(stairs)) != len(stairs) or len(connectors) != len(config.get("routes", [])):
        raise ValueError("Stair connector IDs must be unique")
    rng = np.random.default_rng(settings.get("seed", 0))
    for connector_id in stairs:
        name = safe_id(connector_id)
        if name not in connectors:
            raise ValueError(f"Unknown stair connector: {name}")
        entry = connectors[name]
        kind = entry["task"]
        start_floor, goal_floor = entry["start_floor"], entry["goal_floor"]
        if start_floor not in declared_maps or goal_floor not in declared_maps:
            raise ValueError(f"Stair connector {name} needs native maps for floors {start_floor}, {goal_floor}")
        route_path = configured_path(config_path, entry["route"])
        corridor_path = configured_path(config_path, entry["corridor"])
        route = validate_route(read(route_path))
        corridor = load_corridor(corridor_path, scene=read(corridor_path)["scene"], route=route)
        remember({str(route_path): file_hash(route_path), str(corridor_path): file_hash(corridor_path),
                  **dict(corridor["scene_layers_sha256"])})
        stair_settings = {**settings.get("stairs", {}), **entry.get("automatic", {})}
        count = stair_settings.pop("count", 1)
        if type(count) is not int or count < 1:
            raise ValueError("Automatic stair count must be a positive integer")
        selected = set()
        for index in range(count):
            episode_id = f"auto_{name}_{index:04d}"
            try:
                for _ in range(16):
                    joined, cells, source = sample_stair_route(
                        dict(entry, route=route, corridor=corridor),
                        declared_maps[start_floor], declared_maps[goal_floor], objects, rng=rng, **stair_settings)
                    endpoints = (tuple(joined["waypoints"][0]), tuple(joined["waypoints"][-1]))
                    if endpoints not in selected:
                        break
                else:
                    raise ValueError("Could not sample another distinct stair endpoint pair")
                proxy = (corridor["body_proxy_half_extent_m"], corridor["additional_clearance_m"])
                add(episode_id, kind, joined, cells, start_floor, goal_floor, source,
                    float(entry.get("forward_speed_m_s", .4)), float(entry.get("max_seconds", 180)), proxy)
                selected.add(endpoints)
            except ValueError as error:
                rejected.append({"episode_id": episode_id, "reason": str(error)})

    verify_files(inputs)
    output.mkdir(parents=True, exist_ok=False)
    write_lines(output / "episodes.jsonl", episodes)
    report = seal({"schema_version": TASK_SCHEMA, "scene_id": scene_id, "levels": config["levels"],
                   "locomotion": config["locomotion"], "source_navigation_identity": identity(inputs),
                   "sampling_mode": "native_2d_to_convex_3d", "accepted_episodes": len(episodes),
                   "rejected_episodes": rejected, "robot_traversal_verified": False,
                   "input_sha256": inputs, "episodes_sha256": file_hash(output / "episodes.jsonl")})
    write(output / "sampling_report.json", report)
    if not episodes:
        raise ValueError(f"No sampled routes passed Go2 corridor certification. See {output / 'sampling_report.json'}")
    return report
