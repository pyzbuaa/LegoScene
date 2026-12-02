"""Heading-aware action A*, following VLNTube's forward/turn formulation.

Reference: https://github.com/william13077/VLNTube/tree/main/vistube
Motion primitives are checked against the caller's complete body geometry.
"""

from dataclasses import dataclass
import heapq
import math

import numpy as np
from pydantic import Field, model_validator

from ..assets.models import MetadataModel, Positive


STOP, FORWARD, TURN_LEFT, TURN_RIGHT = range(4)
ACTION_NAMES = {STOP: "stop", FORWARD: "forward", TURN_LEFT: "turn_left", TURN_RIGHT: "turn_right"}


class ActionPlannerConfig(MetadataModel):
    forward_step_m: Positive = .25
    turn_angle_deg: Positive = 15
    position_resolution_m: Positive = .125
    goal_tolerance_m: Positive = .125
    turn_cost_m: Positive = .025
    max_expansions: int = Field(default=50000, ge=1)

    @model_validator(mode="after")
    def validate_lattice(self):
        count = 360 / self.turn_angle_deg
        if self.turn_angle_deg > 90 or not math.isclose(count, round(count)):
            raise ValueError("turn_angle_deg must divide 360 and be at most 90")
        if self.position_resolution_m > self.forward_step_m:
            raise ValueError("position_resolution_m must not exceed forward_step_m")
        if self.goal_tolerance_m > self.forward_step_m:
            raise ValueError("goal_tolerance_m must not exceed forward_step_m")
        return self


def wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class _Node:
    x: float
    y: float
    heading: int
    cost: float
    forwards: int
    parent: int
    action: int


def plan_actions(start_xy, start_yaw, goals, queries, config, max_distance_m):
    """Search continuous poses, deduplicating position bins and heading indices.

    Parent records are immutable: merging a position bin cannot corrupt a
    previously generated child's physical transition. No partial path succeeds.
    States are (x, y, yaw); every action, including STOP, has a post-action state.
    """
    if not goals:
        raise ValueError("At least one goal viewpoint is required")
    goal_xy = np.asarray([goal["position_m"][:2] for goal in goals], dtype=float)
    goal_yaw = np.asarray([goal["yaw_rad"] for goal in goals], dtype=float)
    if (not np.isfinite(goal_xy).all() or not np.isfinite(goal_yaw).all()
            or not np.isfinite([*start_xy, start_yaw, max_distance_m]).all() or max_distance_m <= 0):
        raise ValueError("Planner positions, headings and distance limit must be finite and valid")
    origin_x, origin_y = map(float, start_xy)
    step = config.forward_step_m
    turn = math.radians(config.turn_angle_deg)
    heading_count = round(2 * math.pi / turn)
    directions = [(math.cos(start_yaw + i * turn), math.sin(start_yaw + i * turn))
                  for i in range(heading_count)]
    pose_cache, motion_cache = {}, {}

    def free(x, y):
        key = (round(x, 10), round(y, 10))
        if key not in pose_cache:
            pose_cache[key] = bool(queries.is_pose_free((x, y)))
        return pose_cache[key]

    if not free(origin_x, origin_y):
        return {"status": "invalid_start", "expansions": 0}

    def key(node):
        return (round((node.x - origin_x) / config.position_resolution_m),
                round((node.y - origin_y) / config.position_resolution_m), node.heading)

    def heuristic(x, y):
        return max(0., float(np.min(np.hypot(goal_xy[:, 0] - x, goal_xy[:, 1] - y))) - config.goal_tolerance_m)

    nodes = [_Node(origin_x, origin_y, 0, 0., 0, -1, STOP)]
    best = {key(nodes[0]): 0.}
    estimate = heuristic(origin_x, origin_y)
    opened = [(estimate, estimate, 0)]
    expansions = 0
    while opened and expansions < config.max_expansions:
        _, _, index = heapq.heappop(opened)
        node = nodes[index]
        if node.cost > best[key(node)] + 1e-10:
            continue
        expansions += 1
        yaw = wrap_angle(start_yaw + node.heading * turn)
        nearby = np.flatnonzero(np.hypot(goal_xy[:, 0] - node.x, goal_xy[:, 1] - node.y)
                                <= config.goal_tolerance_m + 1e-8)
        goal_index = next((int(i) for i in nearby if abs(wrap_angle(yaw - goal_yaw[i])) <= turn / 2 + 1e-8), None)
        if goal_index is not None:
            chain = []
            while index >= 0:
                chain.append(nodes[index])
                index = nodes[index].parent
            chain.reverse()
            states = [[item.x, item.y, wrap_angle(start_yaw + item.heading * turn)] for item in chain]
            actions = [item.action for item in chain[1:]] + [STOP]
            states.append(states[-1].copy())
            return {"status": "success", "actions": actions, "states": states,
                    "goal_index": goal_index, "distance_m": node.forwards * step,
                    "cost": node.cost, "expansions": expansions}
        for action in (FORWARD, TURN_LEFT, TURN_RIGHT):
            if action == FORWARD:
                dx, dy = directions[node.heading]
                x, y = node.x + step * dx, node.y + step * dy
                forwards, heading, cost = node.forwards + 1, node.heading, step
                if forwards * step + heuristic(x, y) > max_distance_m + 1e-8 or not free(x, y):
                    continue
                edge = (round(node.x, 10), round(node.y, 10), round(x, 10), round(y, 10))
                if edge not in motion_cache:
                    motion_cache[edge] = bool(queries.is_motion_free((node.x, node.y), (x, y)))
                if not motion_cache[edge]:
                    continue
            else:
                x, y, forwards = node.x, node.y, node.forwards
                heading = (node.heading + (1 if action == TURN_LEFT else -1)) % heading_count
                cost = config.turn_cost_m
                # The configured body proxy is rotationally symmetric. Turning
                # therefore preserves the already verified body volume.
            successor = _Node(x, y, heading, node.cost + cost, forwards, index, action)
            state_key = key(successor)
            if successor.cost >= best.get(state_key, math.inf) - 1e-10:
                continue
            best[state_key] = successor.cost
            nodes.append(successor)
            estimate = heuristic(x, y)
            heapq.heappush(opened, (successor.cost + estimate, estimate, len(nodes) - 1))
    return {"status": "expansion_limit" if opened else "no_path", "expansions": expansions}
