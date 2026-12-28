"""Regression tests for short-action collection, control and data admission."""
from types import SimpleNamespace

import numpy as np
import pytest

from legoscene.navigation.locomotion.environment_control import EnvironmentBoundary, EnvironmentController
from legoscene.navigation.spatial.environment import SCHEMA, _cell
from legoscene.navigation.spatial.io import identity, seal
from legoscene.navigation.spatial.profile_sampling import check_landing_exit
from legoscene.navigation.spatial.surface_pipeline import supported_route


def steps(extra=()):
    cells = []
    for start, z, grade in [(0., 0., 0.), (1., .05, 0.), *extra]:
        footprint = np.array([[start, 0.], [start+1., 0.], [start+1., 1.], [start, 1.]])
        cells.append(_cell(len(cells), footprint, np.array([grade, 0., z]), 4., True))
    return seal(dict(schema_version=SCHEMA, position_frame="world_xyz_metres", max_step_m=.06,
                     survey_height_m=4., cells=cells, geometry_sha256=identity(cells)))


def test_swing_support_is_a_measured_tread_and_preserves_raw_feet():
    boundary = EnvironmentBoundary(steps())
    pts = np.array([[1.2, .45, .28], [1.2, .45, .075], [1.2, -.05, .28], [1., .4, .28]])
    before = pts.copy()
    ref = boundary.foot_reference(pts, .04)
    # Raised, stance, void, ambiguous tread boundary.
    np.testing.assert_allclose(ref, [.05, .075, .28, .28])
    np.testing.assert_array_equal(pts, before)
    assert boundary.margins(pts, ref, support_only=True)[0] == pytest.approx(.45)
    assert boundary.margins(pts, ref, support_only=True)[2] < 0


@pytest.mark.parametrize("extra,expected", [((1., .05, 0.), .05), ((1., .10, 0.), .28),
                                            ((1., .05, .01), .28)])
def test_coplanar_overlap_is_allowed_but_not_overlaid_levels_or_ramps(extra, expected):
    b = EnvironmentBoundary(steps([extra]))
    assert b.foot_reference([[1.22,.5,.28]], .05)[0] == pytest.approx(expected)
    assert b.foot_reference([[1.22,.5,.28]], .75)[0] == pytest.approx(.28)


@pytest.mark.parametrize("reverse", [False, True])
def test_stair_ground_applies_to_measured_and_predicted_feet(reverse):
    waypoints = [[.8,.5,0.], [1.2,.5,.05]]
    c = EnvironmentController(steps(), {"waypoints":waypoints[::-1] if reverse else waypoints})
    feet = np.array([[1.1,.4,.28], [1.13,.6,.07], [.9,.4,.02], [.9,.6,.02]])
    _, info = c.apply([1.,.5,.345], np.pi if reverse else 0., [.3,0.,0.], [0.,0.], 0., 1, feet, stride=None)
    assert info["foot_support_reference_z_m"][0] == pytest.approx(.05)
    assert info["foot_support_margins_m"][0] > 0.
    np.testing.assert_allclose(c._foot_ground(np.tile(feet,(4,1)),1)[::4], [.05]*4)
    assert feet[0,2] == .28
    flat = EnvironmentController(steps(), {"waypoints":[[.1,.5,0.],[.9,.5,0.]]})
    np.testing.assert_array_equal(flat._foot_ground(feet, 1), feet[:,2])


def test_downstairs_keeps_last_supported_upper_landing_point():
    path = np.array([[4.,0.,.4],[3.,0.,.4],[2.,0.,.2],[1.,0.,0.],[0.,0.,0.]])
    supports = SimpleNamespace(supports_segment=lambda a,b,h:True)
    obstacles = SimpleNamespace(envelope=SimpleNamespace(root_height_m=.4),
                                clearance=lambda a,b,m:np.ones(len(a), bool))
    _, route = supported_route(path,supports,obstacles,.06,"downstairs",{},"Go down.",None,
                               preserve_entry=True)
    np.testing.assert_allclose(route[1], path[1])
    check_landing_exit(route)


@pytest.mark.parametrize("adjacent, approach_z, expected", [
    (.13, .05, .05),  # Gentle step attached to an ascending flight.
    (-.03, .05, .28),  # Different direction.
    (.05, .05, .28),  # No adjoining flight.
    (.15, .0, .28),   # Do not reinterpret a flat landing.
])
def test_approach_only_extends_a_same_direction_flight(adjacent, approach_z, expected):
    route = dict(waypoints=[[.1,.5,0.], [1.2,.5,approach_z], [1.5,.5,adjacent]])
    c = EnvironmentController(steps(), route)
    foot = np.array([[1.18,.5,.28]])
    assert c._foot_ground(foot,1)[0] == pytest.approx(expected)
    assert c._foot_ground(foot,0)[0] == .28
    assert c._foot_ground(foot,3)[0] == .28


@pytest.mark.parametrize("reverse", [False, True])
def test_gentle_connector_between_flights_keeps_landing_guard(reverse):
    route = [[.1,.5,-.1], [.5,.5,0.], [1.5,.5,.05], [1.5,.9,.15]]
    c = EnvironmentController(steps(), {"waypoints": route[::-1] if reverse else route})
    foot = np.array([[1.18,.5,.28]])
    assert c.boundary.foot_reference(foot, .04)[0] == pytest.approx(.05)
    assert c._foot_ground(foot, 2)[0] == pytest.approx(.28)
