import numpy as np
import pytest

from legoscene.navigation.locomotion.environment_control import EnvironmentBoundary, EnvironmentController
from legoscene.navigation.spatial.environment import SCHEMA, _cell
from legoscene.navigation.spatial.io import identity, seal


def corridor(step=.05):
    cells = [_cell(i, np.array([[i, 0.], [i+1., 0.], [i+1., 1.], [i, 1.]]),
                   np.array([0., 0., i*step]), 4., True)
             for i in range(2)]
    return seal(dict(schema_version=SCHEMA, position_frame="world_xyz_metres",
                     max_step_m=.06, survey_height_m=4., cells=cells,
                     geometry_sha256=identity(cells)))


@pytest.mark.parametrize("step", [0., .05])
def test_edge_margin_uses_union_including_tread_connections(step):
    boundary = EnvironmentBoundary(corridor(step))
    points = np.array([[1., .5, .35], [1., .03, .35], [1., -.001, .35]])
    margins = boundary.margins(points, np.zeros(3))
    np.testing.assert_allclose(margins, [.5, .03, -.001], atol=2.e-6)
    assert boundary.memberships(points[0]) == ["ENV0000", "ENV0001"]
    starts = np.array([[.9, .5, 0.], [.9, .03, 0.]])
    ends = np.array([[1.1, .5, step], [1.1, .03, step]])
    assert boundary.clear_segments(starts, ends, .05).tolist() == [True, False]
    assert boundary.lateral_penalty(starts, ends)[0] < boundary.lateral_penalty(starts, ends)[1]


def test_small_environment_excursion_remains_a_measured_physical_state():
    spec = corridor(0.)
    route = dict(waypoints=[[0.5, 0.5, 0.], [1.5, .5, 0.]], environment_margin_m=.05)
    controller = EnvironmentController(spec, route)
    position = [1., -.001, .3]
    command, info = controller.apply(position, np.pi/2, [.2, 0., 0.], [0., 0.], 0., 1)
    assert info["status"] == "ok"
    assert not info["inside"] and info["containing_cell_ids"] == []
    assert info["root_slack_m"] == pytest.approx(-.001, abs=2.e-6)
    assert command[0] > 0. and command[1] == 0.


def test_descending_speed_responds_to_measured_foot_edge_clearance():
    controller = EnvironmentController(corridor(.05),
        dict(waypoints=[[1.1,.5,.05], [.8,.5,0.]], environment_margin_m=.05))
    feet = [[1.5,.01,.07], [1.5,.6,.07], [1.8,.4,.07], [1.8,.6,.07]]
    command, info = controller.apply([1.5,.5,.35], np.pi, [.3,0.,0.],
                                     [-.3,0.], 0., 1, feet)
    assert 0. <= command[0] < .26
    assert info["status"] == "ok" and info["stability_speed_limit_m_s"] < .26


def test_heading_constraint_does_not_countersteer_a_requested_turn():
    controller = EnvironmentController(corridor(.05),
        dict(waypoints=[[1.1,.5,.05], [.8,.5,0.]], environment_margin_m=.05))
    feet = [[1.1,.01,.07], [1.1,.6,.07], [1.4,.4,.07], [1.4,.6,.07]]
    command, _ = controller.apply([1.1,.5,.35], np.pi, [.3,0.,-.5],
                                  [-.3,0.], 0., 1, feet)
    assert command[2] <= 0.


def test_stalled_turn_recovers_inside_supported_space():
    controller = EnvironmentController(corridor(0.),
        dict(waypoints=[[.5,.5,0.], [1.5,.5,0.]], environment_margin_m=.05))
    for i in range(24):
        # Small stance oscillations are not sustained heading progress.
        heading = .015 * (-1)**i
        command, info = controller.apply([1.,.5,.3], heading, [0.,0.,.5], [0.,0.], .3*(-1)**i, 1)
        assert command[0] == 0. and not info["turn_recovery_active"]
    command, info = controller.apply([1.,.5,.3], 0., [0.,0.,.5], [0.,0.], 0., 1)
    assert command[0] > 0. and info["turn_recovery_active"]
    recovered, info = controller.apply([1.,.5,.3], 0., [.4,0.,.5], [0.,0.], 0., 1,
                                       recovering=True)
    assert not info["turn_recovery_active"] and recovered[0] == pytest.approx(.4)


def test_blocked_turn_can_retreat_on_supported_level_ground():
    controller = EnvironmentController(corridor(0.),
        dict(waypoints=[[.5,.5,0.], [1.5,.5,0.]], environment_margin_m=.05))
    feet = [[.8,.4,.02], [.8,.6,.02], [1.2,.4,.02], [1.2,.6,.02]]
    command, info = controller.apply([1.,.5,.3], 0., [.4,0.,.5], [0.,0.], 0., 1, feet,
                                     recovering=True, reverse_turn=True)
    assert command[0] < 0. and info["reverse_turn_recovery"]


@pytest.mark.parametrize("index", [1, 2])
def test_landing_waits_for_hind_feet_across_waypoint_switch(index):
    route = dict(waypoints=[[.1,.5,0.], [1.2,.5,.05], [1.2,.9,.05]])
    controller = EnvironmentController(corridor(), route, forward_speed=.42)
    feet = np.array([[.96,.4,.02], [.96,.6,.02], [1.34,.4,.07], [1.34,.6,.17]])
    command, info = controller.apply([1.15,.5,.35], 0., [.6,0.,.5], [.2,0.], 0., index,
                                     feet, recovering=True, reverse_turn=True)
    assert info["landing_crossing"] and not info["reverse_turn_recovery"]
    assert command == pytest.approx([.42, 0., 0.])
    # Foot height can differ during swing even with all projections on the platform.
    turn = [0., 0., .5]
    command, info = controller.apply([1.28,.5,.35], 0., turn, [0.,0.], 0., 2,
                                     feet + [.13,0.,0.])
    assert not info["landing_crossing"] and command == turn
    # Do not re-enter crossing when a foot swings back during the turn.
    command, info = controller.apply([1.22,.5,.35], .2, turn, [0.,0.], 0., 2, feet)
    assert not info["landing_crossing"] and command == turn


@pytest.mark.parametrize("turn", [True, False])
def test_stalled_ascent_recovers_across_waypoint_and_releases_on_foot_clearance(turn):
    from legoscene.navigation.locomotion.run import ProgressRecovery
    route = dict(waypoints=[[.8,.5,0.], [1.2,.5,.05],
                            [1.2,.9,.05] if turn else [1.85,.5,.05]],
                 environment_margin_m=.05, stair_edge_margin_m=.1)
    control = EnvironmentController(corridor(), route)
    recovery = ProgressRecovery(dict(waypoints=[1,2], after_s=2., duration_s=1.5,
                                     speed=.4, max_attempts=2, end_on_progress_m=.1,
                                     recover_when_turning=True))
    feet = np.array([[.96,.4,.02],[.96,.6,.02],[1.34,.4,.07],[1.34,.6,.07]])
    position = [1.15,.5,.35]
    kind, cmd = ("left", [0.,0.,.5]) if turn else ("forward", [.5,0.,0.])
    def advance(t, index, angle):
        stride = control.landing_stride(position, angle, index, feet, cmd)
        _, active = recovery.update(t, position, route["waypoints"][index], index, kind,
                                    cmd[0], heading=angle, stride=stride)
        return control.apply(position, angle, cmd, [0.,0.], 0., index, feet,
                             stride=stride, recovering=active, reverse_turn=True)
    for t, i, a in [(0.,1,0.), (1.,1,-.15), (1.98,2,-.05), (2.,2,0.)]:
        result, info = advance(t,i,a)
        assert not info["reverse_turn_recovery"] and info["edge_margin_m"] == .1
        assert info["landing_recovery"] == (t >= 2.)
        assert result[0] == pytest.approx(.6 if t >= 2. else .5)
        assert result[1] == 0. and abs(result[2]) <= .35
    assert recovery.total_attempts == 1
    result, info = advance(2.01,2,-.78)
    assert 0. <= result[0] <= .3 and result[1] == 0. and 0. < result[2] <= .35
    # All feet supported before the pulse expires. Never carry it into a turn.
    feet[:,0] += .13
    position[0] += .13
    result, info = advance(2.02,2,0.)
    assert recovery.until <= 2.02 and not info["landing_recovery"] and not info["landing_crossing"]
    assert result == pytest.approx(cmd)


def test_landing_preserves_stop_and_requires_supported_runout():
    route = dict(waypoints=[[.1,.5,0.], [1.2,.5,.05], [1.4,.9,.05]])
    controller = EnvironmentController(corridor(), route)
    feet = [[.96,.4,.02], [.96,.6,.02], [1.34,.4,.07], [1.34,.6,.07]]
    stop = [0., 0., 0.]
    for index in (1, 2, 3):
        cmd, info = controller.apply([1.15,.5,.35], 0., stop, [0.,0.], 0., index, feet)
        assert not info["landing_crossing"] and cmd == stop
    # Approach an exterior edge instead of a supported continuation.
    route["waypoints"] = [[.7,.1,0.], [1.1,.83,.05], [1.6,.83,.05]]
    controller = EnvironmentController(corridor(), route)
    _, info = controller.apply([1.1,.83,.35], 1., [0.,0.,.5], [0.,0.], 0., 2, feet)
    assert not info["landing_crossing"]


def test_turn_on_platform_aligns_before_stepping_onto_the_next_flight():
    route = dict(waypoints=[[.4,.3,0.], [.8,.3,0.], [.8,2.,.4]])
    controller = EnvironmentController(corridor(), route)
    command, _ = controller.apply([.8,.3,.3], 1., [.4,0.,.5], [0.,0.], 0., 2)
    assert command == pytest.approx([0., 0., .5])
    command, _ = controller.apply([.8,.3,.3], np.pi/2, [.4,0.,0.], [0.,0.], 0., 2)
    assert command == pytest.approx([.4, 0., 0.])


def test_deep_landing_preserves_planned_approach_speed():
    route = dict(waypoints=[[.1,.5,0.], [1.4,.5,.05], [1.4,.9,.05]])
    controller = EnvironmentController(corridor(), route)
    feet = [[.85,.4,.02], [.85,.6,.02], [1.25,.4,.07], [1.25,.6,.07]]
    command, info = controller.apply([1.05,.5,.35], 0., [.4,0.,.08], [.4,0.], 0., 1, feet)
    assert info["landing_crossing"]
    assert command == pytest.approx([.4, 0., .08])


def test_level_turn_keeps_requested_command_even_with_swing_foot():
    controller = EnvironmentController(corridor(0.),
        dict(waypoints=[[.5,.5,0.], [1.,.5,0.], [1.,.8,0.]]))
    feet = [[.8,.4,.02], [.8,.6,.02], [1.2,.4,.02], [1.2,.6,.18]]
    command, info = controller.apply([1.,.5,.3], 0., [0.,0.,-.5], [0.,0.], 0., 2, feet)
    assert not info["landing_crossing"]
    assert command == pytest.approx([0., 0., -.5])


def test_final_yaw_wins_over_landing_and_moving_turn_recovery():
    controller = EnvironmentController(corridor(),
        dict(waypoints=[[.1,.5,0.], [1.2,.5,.05], [1.2,.55,.05]], goal_yaw_rad=np.pi/2))
    feet = [[.96,.4,.02], [.96,.6,.02], [1.34,.4,.07], [1.34,.6,.07]]
    for _ in range(30):
        command, info = controller.apply([1.15,.5,.35], 0., [0.,0.,.5], [0.,0.], 0., 2,
                                         feet, aligning_goal=True)
        assert command == pytest.approx([0., 0., .5])
        assert not info["landing_crossing"] and not info["turn_recovery_active"]


@pytest.mark.parametrize("reverse", [False, True])
def test_stair_margin_only_adds_soft_lateral_cost(reverse):
    points = np.array([[.8,.07,0.], [1.2,.07,.05]])
    if reverse:
        points = points[::-1]
    controller = EnvironmentController(corridor(), dict(waypoints=points.tolist(),
                                       environment_margin_m=.05, stair_edge_margin_m=.10))
    boundary = controller.boundary
    # A 7 cm wide strip at either outside edge is in the soft zone, but
    # remains accessible. Internal seams and a 7 cm forward gap are unchanged.
    probes = np.array([[.99,.07,.02],[1.01,.93,.07],[1.,.5,.07],[1.93,.5,.07]])
    dist = boundary.margins(probes, probes[:,2], support_only=True)
    side = controller._shortfall(probes, probes[:,2], dist, np.array([0., 1.]))
    np.testing.assert_allclose(side, [.03,.03,0.,0.], atol=2.e-6)
    a, b = points[:1], points[1:]
    assert boundary.clear_segments(a, b, .05)[0]
    assert boundary.lateral_penalty(a, b, stair_margin=.10)[0] > boundary.lateral_penalty(a,b)[0]
    _, info = controller.apply([1.,.07,.34], np.pi if reverse else 0.,
                               [.25,0.,0.], [0.,0.], 0., 1)
    assert info["edge_margin_m"] == .10


def test_stair_margin_follows_last_stride_but_does_not_delay_landing_turn():
    route = dict(waypoints=[[.8,.5,0.], [1.2,.5,.05], [1.2,.9,.05]],
                 environment_margin_m=.05, stair_edge_margin_m=.10)
    controller = EnvironmentController(corridor(), route)
    feet = np.array([[.97,.4,.02], [.97,.6,.02], [1.34,.4,.07], [1.34,.6,.07]])
    _, info = controller.apply([1.15,.5,.35], 0., [0.,0.,.5], [.2,0.], 0., 2, feet)
    assert info["landing_crossing"] and info["edge_margin_m"] == .10
    _, info = controller.apply([1.25,.5,.35], 0., [0.,0.,.5], [0.,0.], 0., 2, feet + [.10,0.,0.])
    assert not info["landing_crossing"] and info["edge_margin_m"] == .05
    _, info = controller.apply([1.2,.9,.35], 0., [0.,0.,0.], [0.,0.], 0., 3, feet)
    assert info["edge_margin_m"] == .05


def test_previous_single_margin_trajectory_keeps_its_recorded_value():
    controller = EnvironmentController(corridor(), dict(waypoints=[[.8,.5,0.],[1.2,.5,.05]],
                                                       environment_margin_m=.05))
    _, info = controller.apply([1.,.5,.35], 0., [.4,0.,0.], [0.,0.], 0., 1)
    assert info["edge_margin_m"] == .05


@pytest.mark.parametrize("reverse", [False, True])
def test_flat_approach_to_first_tread_does_not_trigger_stair_steering(reverse):
    points = [[.1,.5,0.],[1.35,.5,.05]]
    if reverse:
        points.reverse()
    controller = EnvironmentController(corridor(), dict(waypoints=points, stair_edge_margin_m=.10))
    _, info = controller.apply([.9,.5,.32], 0., [.35,0.,0.], [0.,0.], 0., 1)
    assert info["edge_margin_m"] == .05


@pytest.mark.parametrize("bad", [.04, .21, float("nan")])
def test_reject_invalid_stair_margin(bad):
    with pytest.raises(ValueError, match="Stair edge margin"):
        EnvironmentController(corridor(), dict(waypoints=[[.5,.5,0.],[1.5,.5,.05]],
                                               environment_margin_m=.05, stair_edge_margin_m=bad))


def test_real_flight_keeps_momentum_at_crest_until_feet_clear():
    route = dict(waypoints=[[.25,.5,-.11], [1.2,.5,.05], [1.2,.9,.05]],
                 environment_margin_m=.05, stair_edge_margin_m=.1)
    c = EnvironmentController(corridor(), route)
    feet = np.array([[.76,.4,.02],[.76,.6,.02],[1.14,.4,.07],[1.14,.6,.07]])
    command, meta = c.apply([.95,.5,.33],0.,[.4,0.,0.],[.4,0.],0.,1,feet)
    assert meta['landing_crossing'] and not meta['landing_recovery']
    assert command == pytest.approx([.56,0.,0.])
    command, meta = c.apply([.95,.5,.33],.4,[.4,0.,0.],[.4,0.],0.,1,feet)
    assert command[0] <= .5
    command, meta = c.apply([1.28,.5,.36],0.,[0.,0.,.45],[0.,0.],0.,2,feet + [.33,0.,0.])
    assert not meta['landing_crossing'] and command == pytest.approx([0.,0.,.45])

def test_only_advance_past_cleared_switchback_with_supported_feet():
    route = {'waypoints':[[.4,.1,-.2],[.4,.6,0.],[1.4,.6,0.],[1.4,.1,.2]]}
    ctl = EnvironmentController(corridor(0.),route)
    feet = np.array([[.6,.45,.02],[.6,.75,.02],[.8,.45,.02],[.8,.75,.02]])
    point = [.71,.55,.31]
    assert not ctl.passed_switchback(point,1,.31,feet)
    ctl.cleared_landing=1
    assert ctl.passed_switchback(point,1,.31,feet)
    assert not ctl.passed_switchback(point,2,.31,feet)
    assert not ctl.passed_switchback(point,3,.31,feet)
    assert not ctl.passed_switchback([.35,.6,.31],1,.31,feet)
    assert not ctl.passed_switchback([.70,.37,.31],1,.31,feet)
    assert not ctl.passed_switchback([.70,.55,.12],1,.31,feet)
    feet[-1,2] = -.03
    assert not ctl.passed_switchback(point,1,.31,feet)
    feet[-1]=[.8,.01,.02]
    assert not ctl.passed_switchback(point,1,.31,feet)


def test_short_switchback_approach_aligns_and_reduces_run_up_only_near_base():
    route = {'waypoints':[[.4,.1,-.2],[.4,.6,0.],[1.4,.6,0.],[1.4,-4.,.9]]}
    ctl = EnvironmentController(corridor(0.), route)
    def apply(angle):
        return ctl.apply([1.4,.68,.31], -np.pi/2 + angle, [.4,0.,0.],
                         [0.,0.], 0., 3)[0]
    assert apply(.14)[0] == pytest.approx(.4)
    ctl.short_approach=3
    assert apply(.14)[0] == 0 and apply(.14)[2] < 0
    assert apply(.06)[0] == pytest.approx(.28)

@pytest.mark.parametrize("end,angle,speed", [
    ([1.95,.5,.05],0.,1.), ([1.7,.5,.05],0.,.56),
    ([1.95,.87,.05],0.,.56), ([1.95,.5,.05],.23,.56),
])
def test_continue_approach_speed_only_on_long_aligned_exit(end,angle,speed):
    route=dict(waypoints=[[.25,.5,-.11],[1.2,.5,.05],end],
               environment_margin_m=.05,stair_edge_margin_m=.1)
    c=EnvironmentController(corridor(),route,forward_speed=1.)
    feet=np.array([[.76,.4,.02],[.76,.6,.02],[1.14,.4,.07],[1.14,.6,.07]])
    stride=c.landing_stride([.95,.5,.33],angle,1,feet,[1.,0.,0.])
    assert stride is not None and stride.command[0]==pytest.approx(speed)
