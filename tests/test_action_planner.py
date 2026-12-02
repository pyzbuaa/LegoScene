import math

import pytest
from pydantic import ValidationError
from shapely.geometry import LineString, Point, box

from legoscene.navigation.action_planner import (
    FORWARD, STOP, TURN_LEFT, TURN_RIGHT, ActionPlannerConfig, plan_actions, wrap_angle,
)


class GeometryQueries:
    """Analytic collision oracle for planner tests; runtime uses PhysX."""

    metadata = {"query_backend": "analytic test geometry"}

    def __init__(self, support, obstacles=None):
        self.support = support
        self.obstacles = obstacles

    def is_pose_free(self, xy):
        point = Point(xy)
        return self.support.covers(point) and (self.obstacles is None or not self.obstacles.intersects(point))

    def is_motion_free(self, start, end):
        line = LineString([start, end])
        return self.support.covers(line) and (self.obstacles is None or not self.obstacles.intersects(line))


def viewpoint(x, y, yaw=0):
    return {"position_m": [x, y, 0], "yaw_rad": yaw}


def assert_action_alignment(plan, config, queries):
    assert plan["status"] == "success"
    assert len(plan["states"]) == len(plan["actions"]) + 1
    assert plan["actions"][-1] == STOP
    assert plan["states"][-1] == plan["states"][-2]
    for a, b, action in zip(plan["states"], plan["states"][1:], plan["actions"]):
        assert queries.is_pose_free(a[:2]) and queries.is_pose_free(b[:2])
        if action == FORWARD:
            assert b[:2] == pytest.approx([a[0] + config.forward_step_m * math.cos(a[2]),
                                          a[1] + config.forward_step_m * math.sin(a[2])])
            assert wrap_angle(b[2] - a[2]) == pytest.approx(0)
            assert queries.is_motion_free(a[:2], b[:2])
        else:
            assert b[:2] == a[:2]
            expected = math.radians(config.turn_angle_deg) * (1 if action == TURN_LEFT else -1 if action == TURN_RIGHT else 0)
            assert wrap_angle(b[2] - a[2]) == pytest.approx(expected)
    assert plan["distance_m"] == plan["actions"].count(FORWARD) * config.forward_step_m


def test_diagonal_heading_and_exact_action_state_alignment():
    queries = GeometryQueries(box(0, 0, 4, 4))
    config = ActionPlannerConfig()
    goals = [viewpoint(2.5, 2.5, math.pi / 4)]
    plan = plan_actions((.5, .5), 0, goals, queries, config, 5)
    assert_action_alignment(plan, config, queries)
    assert any(abs(b[0] - a[0]) > .01 and abs(b[1] - a[1]) > .01
               for a, b in zip(plan["states"], plan["states"][1:]))
    assert math.dist(plan["states"][-1][:2], (2.5, 2.5)) <= config.goal_tolerance_m
    assert plan == plan_actions((.5, .5), 0, goals, queries, config, 5)


def test_turning_through_pi_wrap_and_stop_only():
    queries = GeometryQueries(box(0, 0, 4, 4))
    config = ActionPlannerConfig()
    plan = plan_actions((1, 1), math.radians(179), [viewpoint(1, 1, math.radians(-166))], queries, config, 1)
    assert plan["actions"] == [TURN_LEFT, STOP]
    assert_action_alignment(plan, config, queries)
    stop = plan_actions((1, 1), 0, [viewpoint(1, 1)], queries, config, 1)
    assert stop["actions"] == [STOP] and stop["distance_m"] == 0


def test_forward_sweep_prevents_tunneling_through_thin_wall():
    queries = GeometryQueries(box(.99, .99, 1.26, 1.01), box(1.124, .98, 1.126, 1.02))
    assert queries.is_pose_free((1, 1)) and queries.is_pose_free((1.25, 1))
    plan = plan_actions((1, 1), 0, [viewpoint(1.25, 1)], queries,
                        ActionPlannerConfig(goal_tolerance_m=.01), 1)
    assert plan["status"] != "success" and "states" not in plan


def test_obstacle_detour_and_no_partial_success():
    queries = GeometryQueries(box(0, 0, 4, 4), box(1.5, 1, 2.5, 3))
    config = ActionPlannerConfig(turn_angle_deg=30, position_resolution_m=.1)
    plan = plan_actions((1, 2), 0, [viewpoint(3, 2)], queries, config, 8)
    assert_action_alignment(plan, config, queries)
    assert plan["distance_m"] > 2
    limited = plan_actions((1, 2), 0, [viewpoint(3, 2)], queries,
                           ActionPlannerConfig(max_expansions=1), 8)
    assert limited["status"] == "expansion_limit" and "states" not in limited
    invalid = plan_actions((-1, -1), 0, [viewpoint(3, 2)], queries, config, 8)
    assert invalid["status"] == "invalid_start"


@pytest.mark.parametrize("fields", [{"turn_angle_deg": 17}, {"turn_angle_deg": 180},
                                     {"forward_step_m": 0}, {"position_resolution_m": .5},
                                     {"goal_tolerance_m": .5}, {"max_expansions": 0},
                                     {"turn_cost_m": float("nan")}])
def test_invalid_action_config(fields):
    with pytest.raises(ValidationError):
        ActionPlannerConfig(**fields)
