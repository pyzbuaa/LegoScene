"""Regression tests for measured Go2 tracking of sampled 3-D segments."""
import math

import numpy as np
import pytest

from legoscene.navigation.locomotion.corridor import CorridorFilter, contains
from legoscene.navigation.spatial.surface_pipeline import segment_cell


DIAGONAL = (np.zeros(3), np.array([3., 4., 0.]))
HEADING = math.atan2(4., 3.)
NORMAL = np.array([-.8, .6, 0.])
MIDPOINT = np.array([1.5, 2., .32])


def tracker(*cells):
    return CorridorFilter({"schema_version": 1, "position_frame": "world_root_xyz_metres",
                           "cells": list(cells)})


@pytest.fixture
def narrow():
    return tracker(segment_cell(0, *DIAGONAL, (.03, .03), .16))


@pytest.mark.parametrize("offset", [-.018, .018])
def test_oblique_six_cm_corridor_steers_back_without_strafing(narrow, offset):
    position = MIDPOINT + offset * NORMAL
    (vx, vy, turn), info = narrow.apply(position, HEADING, [.4, 0., 0.], [.24, .32], segment=DIAGONAL)
    assert info["status"] == "ok" and info["predicted_inside"]
    assert vx > 0 and vy == 0 and turn * offset < 0
    predicted = np.asarray(info["predicted_root_xyz"])
    assert contains(narrow.spec["cells"][0], predicted)
    assert abs(NORMAL @ (predicted - MIDPOINT)) < abs(offset)


def test_align_before_walking(narrow):
    (vx, vy, turn), _ = narrow.apply(MIDPOINT, HEADING + .55, [.4, 0., 0.], [0., 0.], segment=DIAGONAL)
    assert vx == vy == 0 and turn < 0
    (vx, vy, _), _ = narrow.apply(MIDPOINT, HEADING, [.4, 0., 0.], [0., 0.], segment=DIAGONAL)
    assert vx > 0 and vy == 0


def test_submillimetre_violation_still_stops(narrow):
    command, info = narrow.apply(MIDPOINT + .0301 * NORMAL, HEADING, [.4, 0., 0.],
                                 [.24, .32], segment=DIAGONAL)
    assert info["status"] == "outside_corridor" and not info["inside"]
    assert command == [0., 0., 0.]


def test_overlap_advances_cell_but_keeps_commanded_segment():
    a, b, c = np.array([[0., 0., 0.], [2., 0., 0.], [2., 2., 0.]])
    control = tracker(segment_cell(0, a, b, (.06, .06), .16),
                      segment_cell(1, b, c, (.24, .24), .16))
    (vx, vy, turn), info = control.apply([1.82, 0., .32], 0., [.3, 0., 0.], [.3, 0.], segment=(a, b))
    assert control.index == 1 and len(info["containing_cell_ids"]) == 2
    assert vx > 0 and vy == 0 and abs(turn) < 1e-6


def test_turn_anticipation_changes_only_intermediate_waypoint():
    from legoscene.navigation.locomotion.run import command_for
    route = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]]
    q = [1., 0., 0., 0.]
    assert command_for([.83, 0., .31], q, route, 1, .4)[2] == 1
    assert command_for([.83, 0., .31], q, route, 1, .4, anticipate_turns=True)[2] == 2
    assert command_for([1., .83, .31], q, route, 2, .4, anticipate_turns=True)[2] == 2
    assert command_for([1., .91, .31], q, route, 2, .4, anticipate_turns=True)[1] == "stop"
