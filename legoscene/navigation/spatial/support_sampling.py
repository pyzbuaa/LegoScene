"""Spatial sampling options and semantic endpoints across supported floors."""

import math
import random
from typing import Literal

import numpy as np
from pydantic import Field, model_validator
from shapely import Polygon, covers, points

from ...assets.models import MetadataModel, Point3
from ..candidates import medoids
from ..goals import build_scene_graph, select_goals
from ..sampling import SamplingConfig as BaseSamplingConfig, collect_targets


class FixedTask(MetadataModel):
    start_position_m: Point3
    goal_position_m: Point3
    instruction: str | None = Field(default=None, min_length=1)
    goal_yaw_rad: float | None = None
    passage_prim_path: str | None = None

    @model_validator(mode="after")
    def validate_endpoints(self):
        if self.instruction is not None and not self.instruction.strip():
            raise ValueError("Instruction must contain text")
        if self.passage_prim_path is not None and not self.passage_prim_path.startswith("/World/"):
            raise ValueError("A passage must name a composed USD prim under /World")
        if math.dist(self.start_position_m, self.goal_position_m) < 1e-5:
            raise ValueError("Start and goal must be distinct")
        return self


class SamplingConfig(BaseSamplingConfig):
    """Keep the shared distance, planner and target checks in the base sampler."""

    collection_profile: Literal["action", "journey"] | None = None
    fixed_tasks: list[FixedTask] = Field(default_factory=list)
    endpoint_mode: Literal["support", "object"] | None = None
    task_types: list[Literal["flat", "upstairs", "downstairs", "under_table"]] = Field(
        default_factory=lambda: ["flat", "upstairs", "downstairs"])

    @model_validator(mode="after")
    def validate_spatial_options(self):
        if self.collection_profile != "journey" and any(t.instruction is None for t in self.fixed_tasks):
            raise ValueError("Fixed endpoints require an instruction outside the journey profile")
        if not self.task_types or len(self.task_types) != len(set(self.task_types)):
            raise ValueError("task_types must list distinct task types")
        if self.endpoint_mode == "support" and (self.fixed_tasks or self.target_ids):
            raise ValueError("Support sampling takes no supplied coordinates or object IDs")
        if "under_table" in self.task_types and (self.endpoint_mode == "object" or self.target_ids
                or any(not t.passage_prim_path for t in self.fixed_tasks) or len(self.task_types) != 1):
            raise ValueError("Sample under_table separately as a static passage on the shared map")
        if any(t.passage_prim_path for t in self.fixed_tasks) and any(
                not t.passage_prim_path for t in self.fixed_tasks):
            raise ValueError("Sample static passages separately from executable fixed tasks")
        if self.fixed_tasks and self.target_ids:
            raise ValueError("Fixed endpoints do not need sampled object target IDs")
        return self


def room_medoids(candidates, rng):
    samples = np.asarray([rng.choice(candidates) for _ in range(2000)])
    return medoids(samples)


def opposing_face_offsets(normal, config, rng):
    """Use the original random sampling of each opposing face's 60-degree sector."""
    minimum = config.min_goal_distance_m ** 2
    maximum = config.max_goal_distance_m ** 2
    for _ in range(1000):
        radius = math.sqrt(minimum + rng.random() * (maximum - minimum))
        theta = 2 * math.pi * rng.random()
        direction = np.array([math.cos(theta), math.sin(theta)])
        if direction @ normal >= math.cos(math.radians(30)):
            yield radius * direction


def support_room_starts(positions, node_ids, rooms, rng):
    """Select the existing room representatives from supported XYZ nodes."""
    positions = positions[node_ids]
    xy = points(positions[:, :2])
    index_by_position = {tuple(position): int(node) for position, node in zip(positions, node_ids)}
    starts = []
    for room in rooms:
        if room.get("type", "").lower() in {"stair", "elevator"}:
            continue
        polygon = Polygon(room["vertices"], room.get("holes", []))
        eligible = positions[covers(polygon, xy)]
        if len(eligible):
            starts.extend(index_by_position[tuple(position)] for position in room_medoids(eligible, rng))
    return list(dict.fromkeys(starts))


def support_scene_candidates(stage, floors, scenes, catalog, positions, config):
    """Reuse LegoScene's room start and relational-goal selection on all declared floors."""
    starts, rooms, graphs, goals, rejected = {}, {}, {}, [], []
    rng = random.Random(1024)
    for floor, scene in scenes.items():
        starts[floor] = support_room_starts(positions, floors[floor], scene["rooms"], rng)
        rooms[floor] = {room["id"]: room for room in scene["rooms"]}
        targets, rejected_targets = collect_targets(stage, scene, catalog)
        rejected.extend(rejected_targets)
        graphs[floor] = build_scene_graph(stage, targets)
        goals.extend((floor, goal) for goal in select_goals(targets, graphs[floor], config.seed))

    available = {goal["instance_id"] for _, goal in goals}
    unknown = set(config.target_ids) - available
    if unknown:
        raise ValueError("Unknown target_ids: " + ", ".join(sorted(unknown)))
    if config.target_ids:
        goals = [(floor, goal) for floor, goal in goals if goal["instance_id"] in config.target_ids]
    return starts, rooms, graphs, goals, rejected
