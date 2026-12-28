from legoscene.navigation.locomotion.run import ProgressRecovery


def recovery():
    return ProgressRecovery({
        "waypoints": [1], "after_s": 1., "duration_s": .5, "speed": .5,
        "max_attempts": 2, "reset_progress_m": .5,
    })


def test_successful_progress_replenishes_recovery_budget_on_a_long_flight():
    controller = recovery()
    goal = [0., 10., 1.]
    for time in (0., 1., 2., 3., 4.):
        controller.update(time, [0., 0., 1.], goal, 1, "forward", .4)
    assert controller.attempts == 2
    assert controller.total_attempts == 2
    controller.update(5., [0., .6, 1.], goal, 1, "forward", .4)
    assert controller.attempts == 0
    assert controller.total_attempts == 2
    speed, active = controller.update(6., [0., .6, 1.], goal, 1, "forward", .4)
    assert active and speed == .5
    assert controller.total_attempts == 3


def test_oscillation_and_small_motion_do_not_replenish_recovery_budget():
    controller = recovery()
    goal = [0., 10., 1.]
    for time in range(12):
        controller.update(float(time), [0., .04 * (time % 2), 1.], goal, 1, "forward", .4)
    assert controller.attempts == 2
    assert controller.total_attempts == 2
    _, active = controller.update(20., [0., 0., 1.], goal, 1, "forward", .4)
    assert not active



def test_landing_ignores_yaw_and_lateral_sway_and_stops_at_budget():
    from legoscene.navigation.locomotion.environment_control import LandingStride
    controller = recovery()
    controller.config["end_on_progress_m"] = .1
    def update(t, remaining):
        stride = LandingStride(1,remaining,0.,None)
        return controller.update(t, [0.,t%2,.3], [2.,0.,.4], 2, "left", 0.,
                                 heading=t, stride=stride)[1]
    assert not update(0., .2)
    assert update(1., .2)
    assert not update(1.1, .09)
    assert not update(1.9, .09)
    assert update(2.2, .09)
    assert not any(update(t, .09) for t in [3.,5.,10.,20.])
    assert controller.attempts == controller.total_attempts == 2


def test_transient_loss_of_support_cannot_reset_landing_attempt_count():
    from legoscene.navigation.locomotion.environment_control import LandingStride
    controller = recovery()
    controller.config["waypoints"] = [1,2]
    stride = LandingStride(1,.18,0.,None)
    def advance(t, contact):
        return controller.update(t, [0.,0.,.3], [1.,0.,.4], 2, "forward", .4,
                                 stride=stride if contact else None)[1]
    for i in range(5):
        assert not advance(2*i, True)
        assert advance(2*i+1., True) == (i < 2)
        assert not advance(2*i+1.1, False)
    assert controller.total_attempts == 2


def test_asymmetric_corridor_tracks_the_planned_centerline():
    import math
    from legoscene.navigation.locomotion.build_corridor import prism
    from legoscene.navigation.locomotion.corridor import CorridorFilter

    cell = prism("flight", "flight", (-.26, .10, -2., 12.), (0., 0.), 0.)
    cell.update(reference_start_ground_xyz_m=[0., 0., 0.],
                reference_end_ground_xyz_m=[0., 10., 0.])
    spec = {"schema_version": 1, "position_frame": "world_root_xyz_metres", "cells": [cell]}
    controller = CorridorFilter(spec)
    command, info = controller.apply([0., 5., .4], math.pi / 2, [.5, 0., 0.], [0., .5])
    assert command[0] == .5
    assert abs(command[2]) < 1e-8
    assert info["predicted_inside"]
    from legoscene.navigation.locomotion.corridor import reference_center_xy
    assert (reference_center_xy(cell, [0., 5., .4]) == [0., 5.]).all()


def test_blocked_stair_turn_can_recover_when_explicitly_enabled():
    controller = recovery()
    controller.config["recover_when_turning"] = True
    goal = [0., 10., 1.]
    controller.update(0., [0., 0., 1.], goal, 1, "left", 0.)
    speed, active = controller.update(1., [0., 0., 1.], goal, 1, "left", 0.)
    assert active and speed == .5


def test_turn_recovery_uses_measured_heading_progress():
    controller = recovery()
    controller.config["recover_when_turning"] = True
    goal = [0., 10., 1.]
    for t in range(4):
        _, active = controller.update(t, [0.,0.,1.], goal, 1, "left", 0., heading=t*.2)
        assert not active
    speed, active = controller.update(4., [0.,0.,1.], goal, 1, "left", 0., heading=.6)
    assert active and speed == .5


def test_recovery_noise_takes_priority_over_continuous_policy_sampling():
    from legoscene.navigation.locomotion.run import choose_action_noise

    policy, recovery_std = object(), object()
    assert choose_action_noise(policy, recovery_std, True) is recovery_std
    assert choose_action_noise(policy, recovery_std, False) is policy
    assert choose_action_noise(None, recovery_std, False) is None


def test_goal_requires_the_ordered_final_corridor_cell():
    from legoscene.navigation.locomotion.build_corridor import prism
    from legoscene.navigation.locomotion.corridor import CorridorFilter
    from legoscene.navigation.locomotion.run import command_for
    cells = [prism('a', '', (-1., 1., -1., 1.), (0., 0.), 0.),
             prism('b', '', (-1., 1., .5, 2.), (0., 0.), 0.)]
    controller = CorridorFilter({'schema_version': 1, 'position_frame': 'world_root_xyz_metres', 'cells': cells})
    assert controller.index == 0
    assert controller.final_cell_ready([0., .8, .4])
    assert controller.index == 0
    assert not controller.final_cell_ready([0., 0., .4])
    _, kind, index = command_for([0., 0., .4], [1., 0., 0., 0.], [[0., 0., 0.]], 0, .4,
                                 final_waypoint_ready=False)
    assert kind != 'stop' and index == 0


def test_sampled_object_goal_requires_facing_before_stop():
    import math

    from legoscene.navigation.locomotion.run import command_for

    route = [[0., 0., 0.], [1., 0., 0.]]
    command, kind, index = command_for([1., 0., .4], [1., 0., 0., 0.], route, 1, .4,
                                       goal_yaw_rad=math.pi / 2)
    assert kind == "left" and index == 1 and command[0] == 0.
    quarter_turn = [math.sqrt(.5), 0., 0., math.sqrt(.5)]
    _, kind, index = command_for([1., 0., .4], quarter_turn, route, 1, .4, goal_yaw_rad=math.pi / 2)
    assert kind == "stop" and index == 2
