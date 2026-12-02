"""Object-goal tasks with sampled starts, reference paths and optional visibility checks."""

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
from pydantic import Field, model_validator
from shapely.geometry import Point, Polygon

from ..assets.artvip import file_hash
from ..assets.models import MetadataModel, Positive
from ..scene.common import save_json
from .config import NavigationConfig
from .action_planner import ACTION_NAMES, ActionPlannerConfig, plan_actions
from .paths import compute_goal_distances, validate_graph
from .candidates import opposing_face_viewpoint, representative_starts


class SamplingConfig(MetadataModel):
    seed: int = Field(default=1025, ge=0)
    episodes_per_target: int = Field(default=5, ge=1, le=5)
    max_episodes: int | None = Field(default=None, ge=1)
    min_path_m: Positive | None = None
    max_path_m: Positive = 15
    min_goal_distance_m: Positive = 1.5
    max_goal_distance_m: Positive = 1.5
    target_ids: list[str] = Field(default_factory=list)
    planner: ActionPlannerConfig = Field(default_factory=ActionPlannerConfig)

    @model_validator(mode="after")
    def validate_ranges(self):
        if self.min_path_m is not None and self.min_path_m > self.max_path_m:
            raise ValueError("min_path_m must not exceed max_path_m")
        if self.min_goal_distance_m > self.max_goal_distance_m:
            raise ValueError("min_goal_distance_m must not exceed max_goal_distance_m")
        if len(self.target_ids) != len(set(self.target_ids)):
            raise ValueError("target_ids must be unique USD instance paths")
        return self


def identity(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def load_sampling_inputs(directory):
    directory = Path(directory).resolve()
    path = directory / "metadata.json"
    metadata = json.loads(path.read_text())
    if metadata.get("schema_version") != "legoscene.navigation.v1":
        raise ValueError("Unsupported navigation map schema")
    agent = NavigationConfig.model_validate(metadata["config"])
    if agent.identity() != metadata["config_sha256"]:
        raise ValueError("Navigation agent configuration hash mismatch")
    if not metadata.get("collision_queries_verified"):
        raise ValueError("Navigation map must have verified collision queries")
    if (metadata.get("edge_axes") != ["+X", "+Y"]
            or not math.isclose(metadata["resolution_m"], agent.navigation.resolution_m)):
        raise ValueError("Navigation coordinate or edge convention mismatch")
    origin = np.asarray(metadata["origin_xy_m"], dtype=float)
    if origin.shape != (2,) or not np.isfinite(origin).all() or not math.isfinite(metadata["elevation_m"]):
        raise ValueError("Navigation origin and elevation must be finite")
    hashes = {str(path): file_hash(path)}
    for name in ("occupancy", "edges"):
        item = directory / f"{name}.npy"
        hashes[str(item)] = file_hash(item)
    expected = dict(metadata["usd_layer_sha256"])
    if not expected or str(Path(metadata["scene_usd"]).resolve()) not in expected:
        raise ValueError("Navigation metadata is missing the source USD identity")
    expected[metadata["scene_json"]] = metadata["scene_json_sha256"]
    for source, checksum in expected.items():
        if file_hash(Path(source)) != checksum:
            raise ValueError(f"Scene changed since navigation generation: {source}")
        hashes[source] = checksum
    scene = json.loads(Path(metadata["scene_json"]).read_text())
    if scene["floor_index"] != metadata["floor_index"] or not math.isclose(scene["elevation_m"], metadata["elevation_m"]):
        raise ValueError("Scene floor does not match the navigation map")
    occupancy = np.load(directory / "occupancy.npy", allow_pickle=False)
    edges = np.load(directory / "edges.npy", allow_pickle=False)
    validate_graph(occupancy, edges)
    if list(occupancy.shape) != metadata["shape"]:
        raise ValueError("Navigation array shape differs from metadata")
    return {"occupancy": occupancy, "edges": edges, "metadata": metadata,
            "scene": scene, "input_sha256": hashes}


def collect_targets(stage, scene, catalog=None):
    from pxr import Tf, Usd, UsdGeom

    if UsdGeom.GetStageUpAxis(stage) != "Z" or not math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1):
        raise ValueError("Targets require a meter-scale, Z-up scene")
    prefix = f"/World/Floor_{scene['floor_index']}"
    instances = []
    for item in scene.get("floor_objects", []) + scene.get("wall_objects", []) + scene.get("small_objects", []):
        name = Tf.MakeValidIdentifier(item["roomId"] + "_" + item["object_name"])
        record = catalog.get(item["assetId"]) if catalog is not None else None
        instances.append({"instance_id": prefix + "/Objects/" + name, "room_id": item["roomId"],
                          "object_name": item["object_name"], "asset_id": item["assetId"],
                          "category": record.category if record is not None else "unknown"})
    for item in scene.get("procedural_objects", []):
        instances.append({"instance_id": prefix + "/Procedural/" + item["id"],
                          "room_id": item["placement"]["room_id"], "object_name": item["id"],
                          "asset_id": None, "category": item["type"]})
    ids = [item["instance_id"] for item in instances]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate target USD instance paths")
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"], useExtentsHint=False)
    targets, rejected = [], []
    for item in sorted(instances, key=lambda item: item["instance_id"]):
        prim = stage.GetPrimAtPath(item["instance_id"])
        if not prim:
            raise ValueError(f"Target instance is missing from USD: {item['instance_id']}")
        if UsdGeom.Imageable(prim).ComputeVisibility() == "invisible":
            rejected.append({"instance_id": item["instance_id"], "reason": "hidden_target"})
            continue
        bbox = bounds.ComputeWorldBound(prim).ComputeAlignedBox()
        low, high = list(bbox.GetMin()), list(bbox.GetMax())
        if not np.isfinite(low + high).all() or any(a >= b for a, b in zip(low, high)):
            rejected.append({"instance_id": item["instance_id"], "reason": "empty_target_geometry"})
            continue
        targets.append({**item, "prim_path": item["instance_id"], "bbox_min_m": low, "bbox_max_m": high})
    return targets, rejected


def cell_positions(cells, metadata):
    cells = np.asarray(cells)
    return np.asarray(metadata["origin_xy_m"]) + (cells[..., ::-1] + .5) * metadata["resolution_m"]


def goal_viewpoints(target, room, navigation, config, rng):
    return opposing_face_viewpoint(target, room, navigation, config, rng)


def sample_tasks(navigation, targets, config, queries, *, progress=None, goal_visible=None):
    metadata = navigation["metadata"]
    rng = np.random.RandomState(config.seed)
    shuffle = random.Random(config.seed)
    starts = representative_starts(navigation)
    minimum_length = config.min_path_m if config.min_path_m is not None else 80 * navigation["metadata"]["resolution_m"]
    rooms = {room["id"]: room for room in navigation["scene"]["rooms"]}
    available = {target["instance_id"] for target in targets}
    if set(config.target_ids) - available:
        raise ValueError("Unknown target_ids: " + ", ".join(sorted(set(config.target_ids) - available)))
    targets = [target for target in targets if not config.target_ids or target["instance_id"] in config.target_ids]
    if any("goal_id" not in target or "relational_goal" not in target for target in targets):
        raise ValueError("Sampling requires VLNTube relationship goals, not an unfiltered instance list")
    task_identity = identity({"inputs": navigation["input_sha256"], "config": config.model_dump(), "targets": targets,
                              "visibility_required": goal_visible is not None})
    requested = len(targets) * config.episodes_per_target
    if config.max_episodes is not None:
        requested = min(requested, config.max_episodes)
    episodes, accepted_targets, outcomes = [], [], []
    for target in targets:
        if len(episodes) == requested:
            break
        target_count = min(config.episodes_per_target, requested - len(episodes))
        goal_info = {key: target[key] for key in ("instance_id", "goal_id", "relational_goal")}
        if target["room_id"] not in rooms:
            raise ValueError(f"Target room is missing: {target['room_id']}")
        views = goal_viewpoints(target, rooms[target["room_id"]], navigation, config, rng)
        if not views:
            outcomes.append({**goal_info, "episodes": 0, "reason": "no_goal_viewpoints"})
            continue
        if goal_visible is not None:
            views = [{**view, "visibility_verified": True} for view in views
                     if goal_visible(target, [*view["position_m"], view["yaw_rad"]])]
            if not views:
                outcomes.append({**goal_info, "episodes": 0,
                                 "reason": "no_visible_goal_viewpoints"})
                continue
        accepted_targets.append({**target, "goal_viewpoints": views, "visibility_verified": goal_visible is not None})
        distances, _ = compute_goal_distances(navigation["occupancy"], navigation["edges"], [view["cell"] for view in views])
        accepted_starts, failures = [], Counter()
        attempts = 0
        room_region = Polygon(rooms[target["room_id"]]["vertices"], rooms[target["room_id"]].get("holes", []))
        shuffle.shuffle(starts)
        for start in starts:
            if len(accepted_starts) == target_count or attempts >= 51:
                break
            start_xy = cell_positions([start], metadata)[0]
            attempts += 1
            endpoint = views[0]["position_m"]
            initial_yaw = math.atan2(endpoint[1] - start_xy[1], endpoint[0] - start_xy[0])
            plan = plan_actions(start_xy, initial_yaw, views, queries, config.planner, config.max_path_m)
            if plan["status"] != "success":
                failures[plan["status"]] += 1
                if progress:
                    progress(target["instance_id"], attempts, len(accepted_starts), plan["status"])
                continue
            # VLNTube removes stationary leading turns and uses the first movement's heading.
            first = next((i for i, action in enumerate(plan["actions"]) if action == 1), 0)
            plan["actions"] = plan["actions"][first:]
            plan["states"] = plan["states"][first:]
            plan["cost"] -= first * config.planner.turn_cost_m
            if not minimum_length - 1e-8 <= plan["distance_m"] <= config.max_path_m + 1e-8:
                failures["path_length_outside_range"] += 1
                continue
            states = plan["states"]
            final_xy = states[-1][:2]
            if not room_region.covers(Point(final_xy)):
                failures["endpoint_outside_goal_region"] += 1
                continue
            if goal_visible is not None and not goal_visible(
                    target, [*final_xy, metadata["elevation_m"], states[-1][2]]):
                failures["goal_not_visible"] += 1
                if progress:
                    progress(target["instance_id"], attempts, len(accepted_starts), "goal_not_visible")
                continue
            view = views[plan["goal_index"]]
            actual_goal_cell = np.floor((np.asarray(final_xy) - metadata["origin_xy_m"])
                                        / metadata["resolution_m"]).astype(int)[::-1].tolist()
            episode_id = "nav_" + identity([task_identity, target["goal_id"], start])[7:31]
            episodes.append({
                "episode_id": episode_id, "trajectory_id": episode_id,
                "floor_index": metadata["floor_index"], "agent_config_sha256": metadata["config_sha256"],
                "target_instance_id": target["instance_id"], "target_prim_path": target["prim_path"],
                "goal_id": target["goal_id"], "relational_goal": target["relational_goal"],
                "start_cell": list(start), "start_position_m": [*states[0][:2], metadata["elevation_m"]],
                "start_yaw_rad": states[0][2],
                "goal_cell": actual_goal_cell, "goal_position_m": [*final_xy, metadata["elevation_m"]],
                "goal_yaw_rad": states[-1][2], "requested_goal_viewpoint": view,
                "reference_path": [[*state[:2], metadata["elevation_m"]] for state in states],
                "reference_states": [[*state[:2], metadata["elevation_m"], state[2]] for state in states],
                "actions": plan["actions"], "action_source": "planned_navigation_primitives",
                "reference_distance_m": plan["distance_m"], "reference_cost_m": plan["cost"],
                "candidate_grid_distance_m": int(distances[start]) * metadata["resolution_m"],
                "continuous_motion_verified": True, "visibility_verified": goal_visible is not None,
                "robot_traversal_verified": False,
                "data_status": "goal_visible" if goal_visible is not None else "geometry_only",
            })
            accepted_starts.append(start_xy.tolist())
            if progress:
                progress(target["instance_id"], attempts, len(accepted_starts), "accepted")
        outcomes.append({**goal_info, "episodes": len(accepted_starts),
                         "attempts": attempts, "planning_failures": dict(failures),
                         "reason": "accepted" if len(accepted_starts) == target_count else "insufficient_valid_action_paths"})
    report = {"schema_version": "legoscene.navigation_tasks.v2", "config": config.model_dump(),
              "input_sha256": navigation["input_sha256"], "sampling_identity": task_identity,
              "agent_config": metadata["config"], "requested_episodes": requested, "accepted_episodes": len(episodes),
              "status": "complete" if episodes and len(episodes) == requested else "partial" if episodes else "empty",
              "goal_selection": "VLNTube_bidirectionally_unique_relationships",
              "candidate_sampling": "VLNTube_room_2000_samples_5_medoids_51_attempts",
              "selected_goal_count": len(targets), "representative_start_cells": starts,
              "minimum_path_m": minimum_length,
              "target_results": outcomes, "visibility_verified": goal_visible is not None, "robot_traversal_verified": False,
              "coordinate_convention": "meters, Z up; positions are ground reference points; yaw radians CCW about +Z",
              "planner": "heading-aware action A*; quantized state deduplication; full paths only",
              "action_names": ACTION_NAMES, "collision_backend": queries.metadata["query_backend"],
              "state_alignment": "state[t] -- action[t] --> state[t+1]; STOP repeats the final state",
              "distance_definition": "planned primitive translation length; turns and STOP add zero distance"}
    return {"episodes": episodes, "targets": accepted_targets, "report": report}


def save_tasks(result, navigation, output):
    from PIL import Image, ImageDraw

    output = Path(output)
    save_json(output / "targets.json", result["targets"])
    with (output / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for episode in result["episodes"]:
            stream.write(json.dumps(episode, ensure_ascii=False, allow_nan=False) + "\n")
    occupancy = navigation["occupancy"]
    rows, columns = occupancy.shape
    scale = max(1, math.ceil(600 / max(rows, columns)))
    image = Image.fromarray(np.where(occupancy, 235, 35).astype(np.uint8)[::-1]).convert("RGB")
    image = image.resize((columns * scale, rows * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    for episode in result["episodes"][:20]:
        origin = navigation["metadata"]["origin_xy_m"]
        resolution = navigation["metadata"]["resolution_m"]
        positions = [((x - origin[0]) / resolution * scale, (rows - (y - origin[1]) / resolution) * scale)
                     for x, y, _ in episode["reference_path"]]
        draw.line(positions, fill=(40, 110, 200), width=max(1, scale))
        for position, color in ((positions[0], (30, 180, 60)), (positions[-1], (220, 70, 30))):
            x, y = position
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    image.save(output / "preview.png")
    save_json(output / "sampling_report.json", result["report"])
