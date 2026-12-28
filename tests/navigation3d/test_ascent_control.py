"""Tight arrival criteria and first-flight feedback in the Go2 collector."""
import math
import pytest

from legoscene.navigation.locomotion.run import AscentControl, command_for


def state(pitch=0., x=0., y=2., z=1., vx=0., vy=0., yaw=0.):
    cp, sp = math.cos(pitch/2), math.sin(pitch/2)
    cy, sy = math.cos(yaw/2), math.sin(yaw/2)
    return [x, y, z, cy*cp, -sy*sp, cy*sp, sy*cp, vx, vy, 0., 0., 0., 0.]


START = (0., 0., 0.)
TOP = (0., 7., 1.5)


def test_pitch_feedback_expires_when_trunk_recovers():
    ctl = AscentControl()
    low = state(pitch=-.02, yaw=1.4)
    stable = state(pitch=-.19, yaw=1.4)
    def active(pose,t):
        return ctl.balance(pose, START, START, TOP, .4, t)
    assert not active(stable, 1.)
    assert active(low, 1.02)
    assert active(stable, 1.30)
    assert not active(stable, 1.34)


@pytest.mark.parametrize('pose,origin,goal', [
    (state(z=.32), START, TOP),
    (state(y=6.5), START, TOP),
    (state(), START, (1., 2., 0.)),
    (state(z=2.5), TOP, (1., -2., 3.)),
    (state(), TOP, START),
])
def test_balance_excludes_run_up_level_ground_landing_and_other_flights(pose,origin,goal):
    ctl = AscentControl()
    assert not ctl.balance(pose,START,origin,goal,.4,0.)


def test_noise_suppression_depends_on_measured_velocity_in_flight_frame():
    ctl = AscentControl()
    assert ctl.drifting(state(vx=.25,vy=.4),START,START,TOP,.04)
    assert ctl.drifting(state(vx=.4,vy=-.25),START,START,(7.,0.,1.5),.04)
    assert not ctl.drifting(state(vx=.25,vy=.4),START,START,TOP,.10)
    assert not ctl.drifting(state(vx=.25,vy=-.4),START,START,TOP,.04)
    assert not ctl.drifting(state(vx=.04,vy=.4),START,START,TOP,.04)
    assert not ctl.drifting(state(vx=.2,vy=.4),START,START,(0.,0.,1.),.04)


@pytest.mark.parametrize('direction', [-1,1])
def test_final_steering_compensates_creep_without_granting_early_stop(direction):
    ctl = AscentControl()
    goal=(2.,0.,0.)
    desired=direction*2.
    leg, pivot=ctl.approach(state(x=1.,y=0.), START,goal,desired)
    assert pivot is None and all(p[1]*direction<0 for p in leg)
    measured=state(x=1.84,y=0.,z=.31)
    leg,pivot=ctl.approach(measured,START,goal,desired)
    assert leg is None and 0<direction*pivot<=.5
    aligned=state(x=1.84,y=0.,z=.31,yaw=desired)
    def command(x,ready=True):
        return command_for(x[:3],x[3:7],[START,goal],1,.4,goal_yaw_rad=desired,
                           final_waypoint_ready=ready,anticipate_turns=True)[1]
    assert command(aligned)!='stop'
    near=state(x=1.94,y=0.,z=.31,yaw=desired)
    assert command(near,False)!='stop'
    assert command(near)=='stop'


def test_small_goal_turns_and_steep_legs_do_not_move_the_reference():
    c=AscentControl()
    assert c.approach(state(y=6.6),START,TOP,-1.)==(None,None)
    assert c.approach(state(y=6.6),START,(0.,7.,0.),1.4)==(None,None)
    assert c.approach(state(y=6.6),START,(0.,7.,0.),None)==(None,None)


def test_noise_hold_expires_after_last_diagonal_motion():
    ctl = AscentControl()
    def drifting(vx, now):
        return ctl.drifting(state(vx=vx, vy=.4), START, START, TOP, .04, now)

    assert not drifting(.11, 1.)
    assert drifting(.25, 1.02)
    assert drifting(.12, 1.10)
    assert drifting(.22, 1.15)
    assert drifting(.10, 1.33)
    assert not drifting(.10, 1.36)


def test_noise_hold_ends_if_forward_motion_or_edge_proximity_ends():
    ctl = AscentControl()
    slip = state(vx=.25, vy=.4)
    straight = state(vx=.09, vy=.4)
    assert ctl.drifting(slip, START, START, TOP, .04, 1.)
    assert not ctl.drifting(straight, START, START, TOP, .09, 1.02)
    assert not ctl.drifting(straight, START, START, TOP, .04, 1.04)
    assert ctl.drifting(slip, START, START, TOP, .04, 1.06)
    assert not ctl.drifting(state(vx=.23, vy=0.), START, START, TOP, .04, 1.08)
    assert not ctl.drifting(straight, START, START, TOP, .04, 1.10)



def test_hind_step_assist_uses_only_lower_rear_foot_and_always_releases():
    from legoscene.navigation.locomotion.run import LandingStepAssist
    lift = LandingStepAssist(["RR_foot","FR_foot","RL_foot","FL_foot"],
                          ["RR_calf_joint","RL_thigh_joint","RL_calf_joint","RR_thigh_joint",
                           "FL_thigh_joint","FL_calf_joint","FR_thigh_joint","FR_calf_joint"])
    heights = [1.57, 1.62, 1.62, 1.62]
    assert lift.command(None, heights, 1.6, 0) is None
    pulse = lift.command(.14, heights, 1.6, 1)
    assert pulse["leg"] == "RR" and pulse['calf']==0 and pulse['thigh']==3
    assert 0 < pulse['weight'] <= 1
    assert lift.command(.33, heights, 1.6, 1) is None
    assert lift.command(.5, [1.62]*4, 1.6, 1) is None
    assert lift.command(None, heights, 1.6, 1) is None
    both = [1.57,1.62,1.57,1.62]
    assert lift.command(.14,both,1.6,2)["leg"] != lift.command(.50,both,1.6,2)["leg"]


def test_hind_target_blend_preserves_unassisted_policy_joints_and_limits():
    import pytest
    torch = pytest.importorskip("torch")
    from legoscene.navigation.locomotion.run import LandingStepAssist
    a = torch.tensor([[.2,-.1,1.,.3]])
    base = torch.tensor([[0.,0.,1.,-1.5]])
    pulse = dict(weight=1.,thigh=2,calf=3,thigh_rad=1.1,calf_rad=-2.2)
    r = LandingStepAssist.blend(a,base,pulse,2.)
    assert r[0].tolist() == pytest.approx([.2,-.1,.4,-2.])
    assert a[0].tolist() == pytest.approx([.2,-.1,1.,.3])


def test_landing_step_corrects_one_low_front_toe_only_when_yawing():
    from legoscene.navigation.locomotion.run import LandingStepAssist
    legs = ("FR", "RL", "FL", "RR")
    lift = LandingStepAssist([l+"_foot" for l in legs],
                              [l+"_"+j+"_joint" for l in legs for j in ("thigh","calf")])
    z = [1.57, 1.57, 1.62, 1.62]
    assert lift.command(.1, z, 1.6, 1)["leg"] == "RL"
    assert lift.command(.1, z, 1.6, 2, heading_error=.4)["leg"] == "FR"
    assert lift.command(.17, [1.62]*4, 1.6, 2)["leg"] == "FR"
    assert lift.command(.48, [1.62]*4, 1.6, 2) is None
    assert lift.command(.1, [1.57]*4, 1.6, 3, heading_error=-.4)["leg"].startswith("R")
