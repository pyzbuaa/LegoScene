"""Single-Go2 collection/state replay. Default is preflight only; --run starts simulation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .paths import ISAACLAB_ROOT, NAVILA_ROOT
from .trajectory import Recorder, load, position_in_root, yaw, wrap
from .corridor import CorridorFilter, load_corridor
from .environment_control import EnvironmentController, load_environment
from .posture import STANDING_ROOT_M, passage_schedule, posture_command

BENCH = NAVILA_ROOT / 'external/NaVILA-Bench'
ROBOT_URL = 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.1/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd'


def resources(gpu):
    query = subprocess.run(['nvidia-smi',f'--id={gpu}',
        '--query-gpu=uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],
        capture_output=True,text=True,check=True)
    uuid, used, total, util = [s.strip() for s in query.stdout.strip().split(',')]
    query = subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                            '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    processes=[line for line in query.stdout.splitlines() if line.startswith(uuid)]
    # No competing compute tasks: this deliberately refuses sharing the active GPU.
    return {'gpu':gpu,'used_mib':int(used),'total_mib':int(total),'utilization_percent':int(util),
            'compute_processes':processes,'idle':not processes and int(used)<2048 and int(util)<15}


def advance_physics(sim, robot, sensors, dt=0.005, decimation=4, apply_effort=None, *, render=True):
    """Exactly 20 ms per policy action, with PD reevaluated every 5 ms."""
    for _ in range(decimation):
        if apply_effort is not None:
            apply_effort()
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(dt)
        for sensor in sensors:
            sensor.update(dt)
    if render:
        sim.render()


GOAL_YAW_TOLERANCE_RAD = math.radians(15)


def command_for(position, orientation, waypoints, index, clearance, forward_speed=0.5,
                turn_threshold=.6, *, final_waypoint_ready=True, goal_yaw_rad=None, anticipate_turns=False):
    # Height is mandatory: the upstairs goal can be directly over downstairs.
    while index<len(waypoints):
        goal=waypoints[index]
        distance=math.hypot(goal[0]-position[0],goal[1]-position[1])
        radius = .12
        if anticipate_turns and 0 < index < len(waypoints)-1:
            previous, following = waypoints[index-1], waypoints[index+1]
            if abs(goal[2]-previous[2]) < .08 and abs(following[2]-goal[2]) < .08:
                incoming = math.atan2(goal[1]-previous[1], goal[0]-previous[0])
                outgoing = math.atan2(following[1]-goal[1], following[0]-goal[0])
                angle = abs(wrap(outgoing-incoming))
                radius += .07 * min(1., max(0., (angle-.95)/.55))
            elif abs(goal[2]-previous[2]) < .08 and following[2] - goal[2] > .35:
                # Leave space for the head when pivoting toward a rising flight.
                radius = min(.30, .45 * math.dist(previous[:2], goal[:2]))
        if (distance<radius and abs(position[2]-clearance-goal[2])<0.22
                and (index<len(waypoints)-1 or final_waypoint_ready)):
            if index == len(waypoints) - 1 and goal_yaw_rad is not None:
                error = wrap(goal_yaw_rad - yaw(orientation))
                if abs(error) > GOAL_YAW_TOLERANCE_RAD:
                    turn = math.copysign(max(.30, min(.50, 1.2 * abs(error))), error)
                    return [0., 0., turn], ("left" if error > 0 else "right"), index
            index+=1
        else:
            break
    if index==len(waypoints):
        return [0.,0.,0.],'stop',index
    goal=waypoints[index]
    target=goal
    if index>0:
        start=waypoints[index-1]
        dx,dy=goal[0]-start[0],goal[1]-start[1]
        length=math.hypot(dx,dy)
        if length>0.:
            along=((position[0]-start[0])*dx+(position[1]-start[1])*dy)/length
            lookahead=min(length,max(0.,along)+0.5)
            target=[start[0]+lookahead*dx/length,start[1]+lookahead*dy/length]
    heading=math.atan2(target[1]-position[1],target[0]-position[0])
    error=wrap(heading-yaw(orientation))
    if abs(error)>turn_threshold:
        turn_rate=math.copysign(max(0.30,min(0.5,1.2*abs(error))),error)
        return [0.,0.,turn_rate],('left' if error>0 else 'right'),index
    # Correct lateral drift while walking, before leaving a narrow stair flight.
    return [forward_speed,0.,max(-0.5,min(0.5,1.2*error))],'forward',index


def validate_route(route):
    if not isinstance(route.get('instruction'),str) or not route['instruction'].strip():
        raise ValueError('Route needs a nonempty instruction')
    points=route.get('waypoints',[])
    if len(points)<2:
        raise ValueError('Route needs at least two waypoints')
    for point in points:
        if len(point)!=3 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in point):
            raise ValueError('Each waypoint must contain three finite metre coordinates')
    clearance=route.get('root_clearance_m',0)
    if not isinstance(clearance,(int,float)) or not math.isfinite(clearance) or clearance<=0:
        raise ValueError('root_clearance_m must be positive and finite')
    if not math.isfinite(route.get('start_yaw',float('nan'))):
        raise ValueError('start_yaw must be a finite angle in radians')
    margin = route.get("environment_margin_m")
    if margin is not None and (not isinstance(margin, (int, float)) or
                               not math.isfinite(margin) or not 0 <= margin <= .20):
        raise ValueError("Environment edge margin must be between 0 and 20 cm")
    stair_margin = route.get("stair_edge_margin_m")
    if "stair_edge_margin_m" in route and (not isinstance(stair_margin, (int, float)) or
            not route.get("environment_margin_m", .05) <= stair_margin <= .20):
        raise ValueError("Invalid stair edge margin")
    if "posture_schedule" in route:
        expected = passage_schedule(points, route.get("overhead_passage"))
        schedule = route["posture_schedule"]
        # Earlier recordings stored the ramps without their intermediate
        # envelope boundaries. Recheck all commanded parameters on replay.
        if (not isinstance(schedule, dict) or clearance != STANDING_ROOT_M
                or any(type(schedule.get(k)) is not int for k in ("axis", "sign"))
                or any(not isinstance(schedule.get(k), (float, int))
                       or not math.isclose(schedule[k], value, rel_tol=0., abs_tol=1e-8)
                       for k, value in expected.items() if k in schedule or k not in ("entry", "leave"))):
            raise ValueError("Scheduled posture differs from the certified crossing")
    threshold=route.get('turn_threshold_rad',.6)
    if not isinstance(threshold,(int,float)) or not math.isfinite(threshold) or not .05<=threshold<=1.:
        raise ValueError('turn_threshold_rad must be in [.05,1]')
    goal_yaw = route.get('goal_yaw_rad')
    if goal_yaw is not None and not isinstance(goal_yaw, (float, int)):
        raise ValueError('Goal yaw must be a finite angle in radians')
    if goal_yaw is not None and not math.isfinite(goal_yaw):
        raise ValueError('Goal yaw must be a finite angle in radians')
    visibility = route.get('goal_visibility')
    if visibility is not None and (not isinstance(visibility, dict)
                                   or not str(visibility.get('prim_path', '')).startswith('/World/')
                                   or type(visibility.get('min_pixels')) is not int
                                   or not 1 <= visibility['min_pixels'] <= 512**2):
        raise ValueError('Goal visibility needs a scene prim path and a positive pixel threshold')
    goal_region=route.get('goal_region')
    if goal_region:
        if any(len(goal_region.get(key,[]))!=3 for key in ('min','max')) or not all(
                math.isfinite(v) for key in ('min','max') for v in goal_region[key]):
            raise ValueError('Goal region requires finite world-root min/max bounds')
        if any(a>=b for a,b in zip(goal_region['min'],goal_region['max'])):
            raise ValueError('Goal region bounds must have positive volume')
    for zone in route.get('speed_zones',[]):
        if any(len(zone.get(k,[]))!=3 for k in ('min','max')):
            raise ValueError('Speed zone bounds require three coordinates')
        if not all(math.isfinite(v) for k in ('min','max') for v in zone[k]):
            raise ValueError('Speed zone bounds must be finite')
        if any(a>=b for a,b in zip(zone['min'],zone['max'])):
            raise ValueError('Speed zone minimum must be below maximum')
        if not math.isfinite(zone.get('speed',0)) or not 0<zone['speed']<=1:
            raise ValueError('Speed zone speed must be in (0,1]')
    recovery=route.get('progress_recovery')
    if recovery:
        if not recovery.get('waypoints') or any(not isinstance(i,int) or not 0<i<len(points) for i in recovery['waypoints']):
            raise ValueError('Recovery must select valid waypoint indices')
        if any(not math.isfinite(recovery.get(k,0)) or recovery.get(k,0)<=0 for k in ('after_s','duration_s','speed')):
            raise ValueError('Recovery timing and speed must be positive and finite')
        if recovery['speed']>1 or not isinstance(recovery.get('max_attempts'),int) or not 1<=recovery['max_attempts']<=10:
            raise ValueError('Recovery speed must be <=1 and max_attempts in [1,10]')
        lateral=recovery.get('lateral_speed',0.)
        if not math.isfinite(lateral) or not 0<=lateral<=.2:
            raise ValueError('Recovery lateral speed must be in [0,0.2]')
        turn=recovery.get('yaw_rate',0.)
        if not math.isfinite(turn) or not 0<=turn<=.5:
            raise ValueError('Recovery yaw rate must be in [0,0.5]')
        if 'action_noise_std' in recovery:
            values=recovery['action_noise_std']
            if len(values)!=12 or not all(math.isfinite(v) and 0<=v<=1 for v in values):
                raise ValueError('Recovery action noise requires 12 standard deviations in [0,1]')
        if type(recovery.get('recover_when_turning', False)) is not bool:
            raise ValueError('Recovery recover_when_turning must be boolean')
        reset_distance = recovery.get('reset_progress_m')
        if reset_distance is not None and (not isinstance(reset_distance, (int, float))
                                          or not math.isfinite(reset_distance) or reset_distance < .2):
            raise ValueError('Recovery reset_progress_m must be finite and at least 0.2 m')
        seed=recovery.get('sampling_seed',17)
        if not isinstance(seed,int) or not 0<=seed<2**32:
            raise ValueError('Recovery sampling requires an integer seed in [0,2**32)')
    sampling=route.get('policy_sampling')
    if sampling:
        values=sampling.get('std',[])
        if len(values)!=12 or not all(math.isfinite(v) and 0<=v<=1 for v in values):
            raise ValueError('Policy sampling requires 12 standard deviations in [0,1]')
        if not isinstance(sampling.get('seed'),int) or not 0<=sampling['seed']<2**32:
            raise ValueError('Policy sampling requires an integer seed in [0,2**32)')
    return route


class LandingStepAssist:
    """Bounded joint-target assist for a toe caught below a landing.

    Only changes the PD targets during a confirmed stall. Never modifies
    the articulation state, the support geometry or the goal condition.
    """
    def __init__(self, foot_names, joint_names):
        self.legs = [(leg, foot_names.index(leg + "_foot"),
                      joint_names.index(leg + "_thigh_joint"),
                      joint_names.index(leg + "_calf_joint")) for leg in ("RL", "RR", "FL", "FR")]
        self.slot = self.selected = None

    def command(self, elapsed, feet_z, height, attempt, *, heading_error=0.):
        if elapsed is None:
            self.slot = self.selected = None
            return None
        # One foot at a time. Let it settle before lifting the other.
        period = .36
        n = int(elapsed / period)
        phase = (elapsed / period - n) / .8
        key = (attempt, n)
        if key != self.slot:
            self.slot = key
            low = [x for x in self.legs[:2] if feet_z[x[1]] < height + .005]
            # If the body yaws on the lip with one front toe stuck on
            # the lower tread, regain paired front support before pushing
            # from behind. Never switch legs mid-swing.
            if abs(heading_error) > .25:
                a, b = self.legs[2:]
                for toe, other in ((a, b), (b, a)):
                    if (feet_z[toe[1]] < height - .015
                            and .005 <= feet_z[other[1]] - height <= .055):
                        low = [toe]
                        break
            self.selected = low[(attempt+n) % len(low)] if low else None
        if self.selected is None or not 0. < phase < 1.:
            return None
        leg, _, thigh, calf = self.selected
        # Unload the toe before swinging it forward so it does not push into
        # the vertical riser. Hold flexion through the middle of the swing.
        ramp = min(1., phase/.25, (1.-phase)/.25)
        weight = math.sin(.5*math.pi*ramp)**2
        swing = min(1., max(0., (phase-.3)/.42))
        # Flex first, then swing toward the step before handing back to
        # the base policy. These are Go2 target angles, in radians.
        return dict(leg=leg, weight=weight, thigh=thigh, calf=calf,
                    thigh_rad=(1.2-.60*swing if leg.startswith("F") else 1.63-.7*swing),
                    calf_rad=-1.88-.32*min(1.,phase/.4))

    @staticmethod
    def blend(action, defaults, targets, clip):
        result = action.clone()
        for joint in ("thigh", "calf"):
            j = targets[joint]
            goal = (targets[joint+"_rad"] - defaults[0,j]) / .25
            result[0,j] += targets["weight"] * (goal - action[0,j])
        return result.clamp(-clip, clip)



class AscentControl:
    """Balance on a rising flight and allow for forward drift during final turns."""

    def __init__(self):
        self.balance_until = -1.
        self.turning = False
        self.drift_until = -1.

    def balance(self, root, start, origin, goal, clearance, now):
        # On a long incline the trunk normally pitches uphill. A nearly level
        # trunk can precede a forward slip. Exclude the run-up and the landing.
        if (goal[2] - origin[2] <= .35 or abs(origin[2] - start[2]) >= .08
                or root[2] - start[2] - clearance < .20 or math.dist(root[:2], goal[:2]) < 1.5):
            self.balance_until = -1.
            return False
        w, x, y, z = root[3:7]
        if 2 * (w*y - z*x) > -.05:
            self.balance_until = now + .30
        return now < self.balance_until

    def drifting(self, root, start, origin, goal, margin, now=0.):
        """Stop injecting recovery noise once moving diagonally near a wall."""
        if margin >= .065 or goal[2] - origin[2] <= .35 or abs(origin[2] - start[2]) >= .08:
            self.drift_until = -1.
            return False
        dx, dy = goal[0] - origin[0], goal[1] - origin[1]
        length = math.hypot(dx, dy)
        vx, vy = root[7:9]
        if length <= 1e-6 or vx*dx + vy*dy <= .25*length:
            self.drift_until = -1.
            return False
        # Avoid reapplying noise between two consecutive strides of a slip.
        if abs(vy*dx - vx*dy) > .2*length:
            self.drift_until = now + .20
        return now < self.drift_until

    def approach(self, root, origin, goal, goal_yaw):
        """Return a steering reference and a turn request, never an arrival."""
        dx, dy = goal[0] - origin[0], goal[1] - origin[1]
        length = math.hypot(dx, dy)
        distance = math.dist(root[:2], goal[:2])
        if (goal_yaw is None or length < .8 or distance > 1.2
                or abs(goal[2] - origin[2]) >= .08):
            return None, None
        angle = wrap(goal_yaw - math.atan2(dy, dx))
        if abs(angle) < 1.4:
            return None, None
        # A nominal spin still creeps forward. Start it slightly before the
        # goal and approach on the outside of the turn. All commands are
        # passed to the normal corridor governor, including this pivot.
        along = ((goal[0]-root[0])*dx + (goal[1]-root[1])*dy) / length
        error = wrap(goal_yaw - yaw(root[3:7]))
        if (self.turning or (along <= 0.18 and distance < .30)) and abs(error) > GOAL_YAW_TOLERANCE_RAD:
            self.turning = True
            return None, math.copysign(max(.30, min(.50, 1.2 * abs(error))), error)
        if self.turning:
            return None, None
        shift = -math.copysign(0.08, angle)
        return tuple((p[0]-shift*dy/length, p[1]+shift*dx/length, p[2]) for p in (origin, goal)), None


def route_speed(position,route,default):
    speed=default
    for zone in route.get('speed_zones',[]):
        if all(a<=v<=b for a,v,b in zip(zone['min'],position,zone['max'])):
            speed=min(speed,zone['speed'])
    return speed


def choose_action_noise(policy_std, recovery_std, recovering):
    if recovering and recovery_std is not None:
        return recovery_std
    return policy_std


class ForwardProgress:
    """Watch route-axis progress independently of crossing/turn controller resets."""

    def __init__(self, waypoints):
        self.waypoints = waypoints
        self.index = None
        self.best = 0.
        self.last = 0.

    def stalled(self, now, position, index, command):
        if (not 0 < index < len(self.waypoints) or command[0] < .12 or abs(command[2]) > .38):
            self.index = None
            return False
        a, b = self.waypoints[index-1:index+1]
        dx, dy = b[0]-a[0], b[1]-a[1]
        length = math.hypot(dx, dy)
        if length < .1:
            self.index = None
            return False
        along = ((position[0]-a[0])*dx + (position[1]-a[1])*dy) / length
        if index != self.index or along >= self.best + .05:
            self.index, self.best, self.last = index, along, now
        return now-self.last >= 4.


class ProgressRecovery:
    """Bounded forward-command pulses when ascent stops making goal progress."""
    def __init__(self,config):
        self.config=config
        self.index=None
        self.best=float('inf')
        self.last_progress=0.
        self.until=-1.
        self.attempts=0
        self.total_attempts=0
        self.budget_start_distance=float('inf')
        self.recovery_start_distance=float('inf')
        self.turn_reference=None
        self.on_landing=False
        self.attempts_by_waypoint={}

    def update(self,time_s,position,goal,index,kind,speed,heading=None,*,stride=None):
        # Crossing takes precedence over a nominal turn. Track forward progress
        # on the incoming flight even if the body has passed its last waypoint.
        if stride is not None:
            index,kind = stride.waypoint,'forward'
        changed = self.on_landing != (stride is not None)
        self.on_landing = stride is not None
        if changed:
            self.until = -1.
            self.last_progress = time_s
            self.turn_reference = None
            self.best = self.budget_start_distance = float('inf')
        can_recover = kind == 'forward' or (self.config and self.config.get('recover_when_turning', False)
                                                and kind in ('left', 'right'))
        if not self.config or index not in self.config['waypoints'] or not can_recover:
            self.last_progress=time_s
            return speed,False
        distance=stride.remaining_m if stride is not None else math.dist(position,goal)
        if index!=self.index or changed:
            if index!=self.index:
                # Brief loss of landing support can switch i -> i+1 -> i.
                # Re-entering the same flight cannot replenish its budget.
                if self.index is not None:
                    self.attempts_by_waypoint[self.index]=self.attempts
                self.attempts=self.attempts_by_waypoint.get(index,0)
            self.index=index
            self.best=distance
            self.last_progress=time_s
            self.budget_start_distance=distance
            self.until=-1.
            self.turn_reference=None
        if kind in ('left','right') and heading is not None:
            if self.turn_reference is None or abs(wrap(heading-self.turn_reference)) >= .08:
                self.turn_reference=heading
                self.last_progress=time_s
        reset_distance = self.config.get('reset_progress_m')
        if (reset_distance is not None and time_s >= self.until
                and distance <= self.budget_start_distance - reset_distance):
            self.attempts=0
            self.budget_start_distance=distance
        if distance<self.best-.03:
            self.best=distance
            self.last_progress=time_s
        delay = self.config['after_s']
        # Correct stalled, yawing approaches before they slide across the
        # two opposite stair lips. Normal ascent and level turns are unchanged.
        if stride is not None and abs(stride.heading_error) > .22:
            delay = min(.65, delay)
        if time_s>=self.until and time_s-self.last_progress>=delay and self.attempts<self.config['max_attempts']:
            self.until=time_s+self.config['duration_s']
            self.last_progress=self.until
            self.attempts+=1
            self.total_attempts+=1
            self.recovery_start_distance=distance
        end_progress=self.config.get('end_on_progress_m')
        if end_progress and time_s<self.until and distance<self.recovery_start_distance-end_progress:
            self.until=time_s
            self.last_progress=time_s
        active=time_s<self.until
        return (max(speed,self.config['speed']) if active else speed),active


def validate_inputs(args):
    """Resolve files and validate replay data before starting any GPU work."""
    if args.policy is None:
        args.policy=args.bench_root/'logs/rsl_rl/go2_vision/2024-09-25_23-22-02/exported/policy.jit'
    if args.mode=='replay':
        if args.episode is None:
            raise ValueError('--episode is required for replay')
        metadata,records=load(args.episode)
        validate_route(metadata['route'])
        if args.scene is None:
            args.scene=Path(metadata['scene'])
        if args.robot_usd is None:
            args.robot_usd=metadata['robot_usd']
        if args.robot_usd!=metadata['robot_usd']:
            raise ValueError('Replay must use the recorded robot asset')
        joints=metadata['joint_names']
        if len(joints)!=12 or len(set(joints))!=12:
            raise ValueError('Recorded Go2 joint names are invalid')
        for row in records:
            for key in ('joint_pos','joint_vel'):
                values=row.get(key,[])
                if len(values)!=12 or not all(math.isfinite(x) for x in values):
                    raise ValueError(f'Invalid replay {key} at index {row["index"]}')
        if args.output is not None and args.output.exists():
            raise ValueError('Replay --output must be a new directory')
    else:
        if args.scene is None or args.route is None:
            raise ValueError('--scene and --route are required for collection')
        requested_route = json.loads(args.route.read_text())
        validate_route(requested_route)
        if requested_route.get("posture_schedule") and not (
                getattr(args, "wtw_profile", None) and
                (getattr(args, "environment", None) or getattr(args, "corridor", None))):
            raise ValueError("Scheduled collection requires the WTW profile and scene geometry")
        if args.robot_usd is None:
            args.robot_usd=ROBOT_URL
        if not args.policy.is_file():
            raise ValueError(f'Missing Go2 policy: {args.policy}')
        if args.output is not None and args.output.exists():
            raise ValueError('--output must be a new directory')
    if not args.scene.is_file():
        raise ValueError(f'Missing prepared scene: {args.scene}; run prepare first')
    if args.mode=='replay' and hashlib.sha256(args.scene.read_bytes()).hexdigest()!=metadata['prepared_scene_sha256']:
        raise ValueError('Replay scene differs from the recorded scene')
    if getattr(args, "environment", None) is not None:
        if args.mode != "collect" or getattr(args, "corridor", None) is not None:
            raise ValueError("Supply one environment corridor for new physical collection")
        manifest = getattr(args, "environment_scene_layers", None)
        layers = json.loads(manifest.read_text()) if manifest else None
        args.environment_spec = load_environment(args.environment, args.scene, requested_route, layers=layers)
    if getattr(args,'corridor',None) is not None:
        if args.mode!='collect':
            raise ValueError('--corridor applies to new collection; state replay does not execute a controller')
        args.corridor_spec=load_corridor(args.corridor, scene=args.scene,
                                       route=json.loads(args.route.read_text()))
        goal_region=json.loads(args.route.read_text()).get('goal_region')
        if goal_region:
            from itertools import product
            from .corridor import contains
            if not all(contains(args.corridor_spec['cells'][-1],p) for p in
                       product(*zip(goal_region['min'],goal_region['max']))):
                raise ValueError('Goal region must be fully inside the final corridor cell')


def parse_options(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--mode',choices=['collect','replay'],default='collect')
    parser.add_argument('--episode',type=Path,help='Existing episode for state replay')
    parser.add_argument('--output',type=Path,help='New collection directory; never overwrites')
    parser.add_argument('--route',type=Path,help='Route JSON for collection')
    parser.add_argument('--environment',type=Path,help='Supported environmental convex corridor JSON')
    parser.add_argument('--environment-scene-layers',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--corridor',type=Path,help='Optional certified convex root-position corridor JSON')
    parser.add_argument('--corridor-horizon',type=float,default=.4,help='Kinematic velocity-filter horizon in seconds')
    parser.add_argument('--draw-corridor',action='store_true',help='Diagnostic rendering only; overlays enter RGB and should not be used for training')
    parser.add_argument('--scene',type=Path)
    parser.add_argument('--bench-root',type=Path,default=BENCH,help='Existing NaVILA-Bench checkout; never downloads')
    parser.add_argument('--policy',type=Path,help='Defaults to the policy bundled with --bench-root')
    parser.add_argument('--wtw-profile', type=Path, help='Walk These Ways Go2 checkpoint companion and gait configuration')
    parser.add_argument('--robot-usd',help='Official Go2 asset; replay uses the asset recorded in episode.json')
    parser.add_argument('--isaaclab-root',type=Path,default=ISAACLAB_ROOT)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--physical-gpu',type=int,help=argparse.SUPPRESS)
    parser.add_argument('--retry-ascent', action='store_true',
                        help='Retry a stalled ascent with the next recovery noise seed')
    parser.add_argument('--seconds',type=float,default=120,help='Maximum episode duration; stops earlier on success or failure')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--forward-speed',type=float,default=0.5)
    parser.add_argument('--action-clip',type=float,default=20.,help='Deployment action bound; official default is 20')
    parser.add_argument('--solver-position-iterations',type=int,default=4)
    parser.add_argument('--solver-velocity-iterations',type=int,default=0)
    parser.add_argument('--physics-substeps',type=int,choices=(4,8),default=4,
                        help='Physics steps per 20 ms policy action; actuator delay stays 20 ms')
    parser.add_argument('--legacy-stabilization',action=argparse.BooleanOptionalAction,default=True,
                        help='Match the checkpoint training configuration: PhysX stabilization enabled')
    parser.add_argument('--diagnostics',action='store_true',help='Save lidar and body state once per simulated second')
    parser.add_argument('--allow-shared-gpu',action='store_true',help='Explicitly allow sharing with existing GPU tasks')
    parser.add_argument('--stream-plans', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--stop-on-recovery', action='store_true',
                        help='Save and reject a demonstration on the first recorded recovery action')
    args=parser.parse_args(argv)
    if not math.isfinite(args.corridor_horizon) or args.corridor_horizon<=0:
        parser.error('--corridor-horizon must be positive and finite')
    if not math.isfinite(args.seconds) or args.seconds<=0:
        parser.error('--seconds must be positive')
    if not math.isfinite(args.forward_speed) or not 0<args.forward_speed<=1.0:
        parser.error('--forward-speed must be in (0, 1.0] m/s')
    if not math.isfinite(args.action_clip) or not 0<args.action_clip<=20:
        parser.error('--action-clip must be in (0,20]')
    if not 1<=args.solver_position_iterations<=64 or not 0<=args.solver_velocity_iterations<=64:
        parser.error('Solver iteration counts must be in [1,64] for position and [0,64] for velocity')
    try:
        validate_inputs(args)
    except (ValueError,KeyError,OSError) as error:
        parser.error(str(error))
    args.wtw = None
    if args.wtw_profile:
        from .walk_these_ways import WalkTheseWaysProfile
        try:
            args.wtw = WalkTheseWaysProfile.load(args.wtw_profile)
        except (TypeError, ValueError, KeyError, OSError) as error:
            parser.error(str(error))
        if args.mode != "collect" or args.physics_substeps != 4:
            parser.error("WTW collection requires four 5 ms physics steps per 20 ms policy action")
    return args


def main():
    args=parse_options()
    physical_gpu = args.gpu if args.physical_gpu is None else args.physical_gpu
    state=resources(physical_gpu)
    print(json.dumps(state,indent=2),flush=True)
    if not args.run:
        print('Preflight only. No simulator or policy loaded. Use --run when the GPU is idle.')
        return
    if not state['idle'] and not args.allow_shared_gpu:
        raise SystemExit('GPU is busy. Refusing to start or disturb existing tasks.')
    # Recheck after a brief interval, without polling or waiting for unrelated tasks.
    time.sleep(1)
    if not resources(physical_gpu)['idle'] and not args.allow_shared_gpu:
        raise SystemExit('GPU became busy. Nothing started.')
    os.environ.setdefault('OMP_NUM_THREADS','1')
    for name in ('isaaclab','isaaclab_assets'):
        sys.path.insert(0,str(args.isaaclab_root/'source'/name))
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=args.headless,enable_cameras=True,device=f'cuda:{args.gpu}')
    app=launcher.app
    try:
        if args.stream_plans:
            from .session import run_many
            run_many(args,app,parse_options,simulate)
        else:
            simulate(args,app)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(wait_for_replicator=False,skip_cleanup=True)


def simulate(args,app):
    # Imports must follow AppLauncher. These are never imported during preflight.
    import numpy as np
    import torch
    import isaaclab.sim as sim_utils
    import isaaclab.utils.math as math_utils
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.actuators import DelayedPDActuatorCfg, ImplicitActuatorCfg
    from isaaclab.sensors import Camera, CameraCfg, RayCaster, RayCasterCfg, ContactSensor, ContactSensorCfg, patterns
    from .policy import Go2Policy, rpy, legacy_lidar_pattern

    replay_meta,replay_rows=(load(args.episode) if args.mode=='replay' else (None,None))
    route=replay_meta['route'] if replay_meta else json.loads(args.route.read_text())
    if replay_meta:
        route=replay_meta['route']
        if hashlib.sha256(args.scene.read_bytes()).hexdigest()!=replay_meta['prepared_scene_sha256']:
            raise ValueError('Replay scene differs from the recorded scene')
    physics_dt=0.02/args.physics_substeps
    cfg=sim_utils.SimulationCfg(dt=physics_dt,render_interval=args.physics_substeps,device=f'cuda:{args.gpu}',
        physx=sim_utils.PhysxCfg(enable_stabilization=args.legacy_stabilization),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.,dynamic_friction=1.,
            friction_combine_mode='multiply',restitution_combine_mode='multiply'))
    sim=sim_utils.SimulationContext(cfg)
    spawn=sim_utils.UsdFileCfg(usd_path=str(args.scene.resolve()))
    spawn.func('/World/Building',spawn)
    corridor_spec=getattr(args,'corridor_spec',None)
    environment_spec=getattr(args,'environment_spec',None)
    corridor_filter=CorridorFilter(corridor_spec,args.corridor_horizon) if corridor_spec else None
    environment_controller = (EnvironmentController(environment_spec, route, args.corridor_horizon,
                                                     forward_speed=args.forward_speed)
                              if environment_spec else None)
    recovery_config = route.get('progress_recovery')
    if environment_controller and recovery_config:
        recovery_config = {**recovery_config, "waypoints": list(range(1, len(route['waypoints']))),
                           "recover_when_turning": True}
    if args.retry_ascent:
        if not (environment_controller and recovery_config and not args.wtw
                and not route.get("policy_sampling") and recovery_config.get("action_noise_std")
                and route["waypoints"][-1][2] > route["waypoints"][0][2] + .15):
            raise ValueError("Recovery resampling requires a stochastic uphill recovery")
        # Keep the signed input plan intact. The actual seed is sealed in
        # effective_progress_recovery with the resulting episode.
        recovery_config["sampling_seed"] = (recovery_config.get("sampling_seed", 17) + 1) % 2**32
    cross_floor = abs(route['waypoints'][-1][2] - route['waypoints'][0][2]) > .15
    ascending = route['waypoints'][-1][2] - route['waypoints'][0][2] > .15
    track_route = (corridor_spec is not None and not args.wtw
                   and corridor_spec.get('task') in ('upstairs', 'downstairs')
                   and route.get('track_reference_segments', False)
                   and all('reference_start_ground_xyz_m' in c for c in corridor_spec['cells']))
    track_route = track_route or (environment_controller is not None and cross_floor and not args.wtw)
    drawing_spec = environment_spec or corridor_spec
    if drawing_spec and args.draw_corridor:
        from pxr import UsdGeom
        from .build_corridor import COLORS, EDGES
        edges = ([(i, (i+1)%4) for i in range(4)]
                 + [(i+4, (i+1)%4+4) for i in range(4)]
                 + [(i, i+4) for i in range(4)]) if environment_spec else EDGES
        for ci,cell in enumerate(drawing_spec['cells']):
            curves=UsdGeom.BasisCurves.Define(sim.stage,f'/World/SafetyCorridor/{cell["id"]}')
            curves.CreateTypeAttr('linear')
            curves.CreateCurveVertexCountsAttr([2]*len(edges))
            curves.CreatePointsAttr([cell['vertices'][k] for edge in edges for k in edge])
            curves.CreateWidthsAttr([.018])
            color = COLORS[ci % len(COLORS)]
            curves.CreateDisplayColorAttr([tuple(int(color[j:j+2],16)/255 for j in (1,3,5))])
    # Custom buildings can carry a PhysicsScene. Keep Isaac Lab's one scene and
    # timestep authoritative; multiple scenes cause inconsistent stepping.
    from pxr import UsdPhysics
    for prim in list(sim.stage.Traverse()):
        if str(prim.GetPath()).startswith('/World/Building/') and prim.IsA(UsdPhysics.Scene):
            print(f'Disabling imported PhysicsScene: {prim.GetPath()}',flush=True)
            prim.SetActive(False)
    light=sim_utils.DistantLightCfg(intensity=1000.)
    light.func('/World/NavigationLight',light)
    start=route['waypoints'][0]
    clearance=route['root_clearance_m']
    angle=route['start_yaw']
    wtw = args.wtw
    schedule = route.get("posture_schedule") if wtw else None
    camera_mount = (0.1, 0., 0.5)
    if replay_meta:
        camera_mount = tuple(replay_meta.get("camera_mount_position_base_m", camera_mount))
    # During scene initialization the USD articulation has straight legs
    # until the joint posture is written. Avoid a toe/step penetration during
    # that single reset, before the simulator attaches the rigid RGB-D rig.
    elevated_reset = bool(ascending and environment_controller and not wtw and replay_rows is None)
    spawn_height = max(clearance, .55) if elevated_reset else clearance
    joint_positions = {'.*L_hip_joint': 0.1, '.*R_hip_joint': -0.1,
                       'F[L,R]_thigh_joint': 0.8, 'R[L,R]_thigh_joint': 1., '.*_calf_joint': -1.5}
    joint_patterns = ['.*_hip_joint', '.*_thigh_joint', '.*_calf_joint']
    if wtw:
        from .walk_these_ways import CAMERA_MOUNT_M, DEFAULT_JOINT_POS, WalkTheseWaysGo2
        camera_mount = CAMERA_MOUNT_M
        spawn_height = .42
        joint_positions = DEFAULT_JOINT_POS
        actuator = ImplicitActuatorCfg(joint_names_expr=joint_patterns,
            effort_limit_sim={'.*_hip_joint': 23.7, '.*_thigh_joint': 23.7, '.*_calf_joint': 35.55},
            velocity_limit_sim={'.*_hip_joint': 30.1, '.*_thigh_joint': 30.1, '.*_calf_joint': 20.07},
            stiffness=0., damping=0., friction=0.)
    else:
        actuator = DelayedPDActuatorCfg(joint_names_expr=joint_patterns,
            effort_limit=40., velocity_limit=30., effort_limit_sim=40., velocity_limit_sim=30.,
            stiffness=40., damping=1., friction=0., min_delay=args.physics_substeps, max_delay=args.physics_substeps)
    robot_cfg=ArticulationCfg(prim_path='/World/Robot',
        spawn=sim_utils.UsdFileCfg(usd_path=args.robot_usd,activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,retain_accelerations=False,
                linear_damping=0.,angular_damping=0.,max_linear_velocity=1000.,
                max_angular_velocity=1000.,max_depenetration_velocity=1.),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False,
                solver_position_iteration_count=args.solver_position_iterations,
                solver_velocity_iteration_count=args.solver_velocity_iterations)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(start[0],start[1],start[2]+spawn_height),
            rot=(math.cos(angle/2),0.,0.,math.sin(angle/2)),joint_pos=joint_positions,
            joint_vel={'.*':0.}),soft_joint_pos_limit_factor=0.9,
        actuators={'base_legs': actuator})
    robot=Articulation(robot_cfg)
    lidar=None
    if args.mode=='collect' and not wtw:
        lidar=RayCaster(RayCasterCfg(prim_path='/World/Robot/Head_lower',
            offset=RayCasterCfg.OffsetCfg(pos=(0.,0.,0.),rot=(0.,-0.991,0.,-0.131)),
            ray_alignment='base',update_period=0.02,
            pattern_cfg=patterns.LidarPatternCfg(func=legacy_lidar_pattern,channels=32,vertical_fov_range=(0.,90.),
                horizontal_fov_range=(-180.,180.),horizontal_res=4.),
            mesh_prim_paths=['/World/Building/RaycastMesh'],debug_vis=False))
    visibility_rule = route.get('goal_visibility') if args.mode == 'collect' else None
    segmentation = 'instance_id_segmentation_fast'
    camera_types = ['rgb', 'distance_to_image_plane']
    if visibility_rule:
        camera_types.append(segmentation)
    camera=Camera(CameraCfg(prim_path='/World/Robot/base/rgbd_camera',
        update_latest_camera_pose=True,
        offset=CameraCfg.OffsetCfg(pos=camera_mount,rot=(-0.5,0.5,-0.5,0.5)),
        spawn=sim_utils.PinholeCameraCfg(horizontal_aperture=54.,clipping_range=(.01,20.)),width=512,height=512,
        # Read buffers only at saved frames, but invalidate on every physics step.
        # Float32 sensor clocks can otherwise leave a 10 Hz capture one frame old.
        data_types=camera_types,colorize_instance_id_segmentation=False,update_period=0.0))
    overview=Camera(CameraCfg(prim_path='/World/Robot/base/overview_camera',
        offset=CameraCfg.OffsetCfg(pos=(-0.8,0.,0.8),rot=(-0.5,0.5,-0.5,0.5)),
        spawn=sim_utils.PinholeCameraCfg(horizontal_aperture=80.),width=512,height=512,
        data_types=['rgb'],update_period=0.0))
    contacts=ContactSensor(ContactSensorCfg(prim_path='/World/Robot/base',history_length=3,update_period=0.005))
    foot_contacts = None
    if args.diagnostics:
        foot_contacts = ContactSensor(ContactSensorCfg(
            prim_path='/World/Robot/.*_foot', history_length=3, update_period=0.005))
    passage_contacts = None
    if args.mode == "collect" and route.get("overhead_passage"):
        if not wtw or drawing_spec is None:
            raise ValueError("An overhead passage needs WTW and scene geometry")
        from .walk_these_ways import PassageContacts
        passage_contacts = PassageContacts(sim.stage, route["overhead_passage"]["prim_path"])
    sim.set_camera_view((18.,8.,5.),(15.,5.,1.5))
    sim.reset()
    print(f'Physics dt={sim.get_physics_dt()} rendering dt={sim.get_rendering_dt()}',flush=True)
    robot.reset(); camera.reset(); overview.reset(); contacts.reset()
    foot_indices = [i for i, name in enumerate(robot.body_names) if name.endswith("_foot")]
    if environment_controller and len(foot_indices) != 4:
        raise ValueError("Expected four Go2 foot bodies for the environment edge check")
    if passage_contacts is not None:
        passage_contacts.reset()
    if foot_contacts is not None:
        foot_contacts.reset()
    if lidar is not None:
        lidar.reset()
    # reset() clears actuator buffers; it does not apply InitialStateCfg to PhysX.
    # Explicitly write the official resting joint posture before the first action.
    initial=robot.data.default_root_state.clone()
    if elevated_reset:
        # Use the requested pose before warmup, identically to normal spawning.
        initial[:, 2] = start[2] + clearance
    robot.write_root_pose_to_sim(initial[:,:7])
    robot.write_root_velocity_to_sim(initial[:,7:])
    robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),robot.data.default_joint_vel.clone())
    robot.set_joint_position_target(robot.data.default_joint_pos.clone())
    sim.forward()
    robot.update(0.005)
    print(f'Initial joints={robot.data.joint_pos[0].tolist()} defaults={robot.data.default_joint_pos[0].tolist()}',flush=True)

    if replay_rows is not None:
        if robot.joint_names != replay_meta['joint_names']:
            raise ValueError('Replay joint order does not match the recorded articulation')
        # State replay: write recorded states, render, do not integrate physics.
        start_wall=time.monotonic()
        replay_recorder=None
        if args.output is not None:
            metadata={k:v for k,v in replay_meta.items() if k not in ('status','num_steps')}
            metadata.update(recording_kind='state_replay',replay_of=str(args.episode.resolve()))
            replay_recorder=Recorder(args.output,metadata)
        status='interrupted'
        try:
            for row in replay_rows:
                if not app.is_running():
                    break
                target=torch.tensor([row['root_state']],device=sim.device)
                robot.write_root_pose_to_sim(target[:,:7])
                robot.write_root_velocity_to_sim(target[:,7:])
                robot.write_joint_state_to_sim(torch.tensor([row['joint_pos']],device=sim.device),
                                              torch.tensor([row['joint_vel']],device=sim.device))
                sim.forward(); sim.render()
                camera.update(0.02); overview.update(0.02)
                if replay_recorder:
                    record={k:v for k,v in row.items() if k not in ('rgb','overview')}
                    rgb,overview_rgb=None,None
                    if 'rgb' in row:
                        rgb=camera.data.output['rgb'][0,:,:,:3].cpu().numpy().copy().astype(np.uint8)
                        overview_rgb=overview.data.output['rgb'][0,:,:,:3].cpu().numpy().copy().astype(np.uint8)
                    replay_recorder.append(record,rgb,overview_rgb)
                remaining=row['time_s']-(time.monotonic()-start_wall)
                if remaining>0:
                    time.sleep(min(remaining,0.02))
            else:
                status='replayed'
        finally:
            if replay_recorder:
                replay_recorder.finish(status)
            print(f'State replay status={status}, source={args.episode}',flush=True)
        return

    if wtw:
        controller = WalkTheseWaysGo2(torch, robot, args.policy, wtw)
    else:
        controller = Go2Policy(torch, math_utils, robot, lidar, args.policy, action_clip=args.action_clip,
                               sampling_seed=route.get('policy_sampling',{}).get('seed',
                                   (recovery_config or {}).get('sampling_seed',17)))
    zero=torch.zeros(1,3,device=sim.device)
    sensors = tuple(sensor for sensor in (lidar, camera, overview, contacts, foot_contacts, passage_contacts)
                    if sensor is not None)

    def step(cmd,noise_std=None,assist=None,*,render=True):
        with torch.inference_mode():
            if wtw:
                action = controller.act(cmd)
                advance_physics(sim, robot, sensors, dt=physics_dt, decimation=args.physics_substeps,
                                apply_effort=controller.apply_effort,render=render)
            else:
                action = controller.act(cmd, noise_std)
                if assist is not None:
                    action = LandingStepAssist.blend(action, robot.data.default_joint_pos, assist, args.action_clip)
                    controller.last_action = action
                robot.set_joint_position_target(robot.data.default_joint_pos+0.25*action)
                advance_physics(sim, robot, sensors, dt=physics_dt, decimation=args.physics_substeps,render=render)
                controller.after_step(cmd)
        return action[0].cpu().tolist()

    output=args.output or Path('runs')/time.strftime('go2_%Y%m%d_%H%M%S')
    metadata={'instruction':route['instruction'],'route':route,
        'recording_kind':'physics_rollout',
        'depth':{'type':'distance_to_image_plane','unit':'meter','dtype':'float32','invalid_value':0,
                 'clipping_range_m':[0.01,20.]},
        'camera_resolution':[512,512],
        'scene':str(args.scene.resolve()),'prepared_scene_sha256':hashlib.sha256(args.scene.read_bytes()).hexdigest(),
        'policy':str(args.policy.resolve()),'policy_sha256':hashlib.sha256(args.policy.read_bytes()).hexdigest(),
        'policy_observation_dim':controller.observation_dim,
        'policy_uses_lidar':controller.uses_lidar,
        'policy_source_commit':'e9d2db12ce5788c0f987d734c0094100b6bc0d3a',
        'robot_usd':args.robot_usd,'joint_names':robot.joint_names,'control_dt':0.02,'rgb_period_s':0.1,
        'forward_speed_m_s':args.forward_speed,
        'solver_position_iterations':args.solver_position_iterations,
        'solver_velocity_iterations':args.solver_velocity_iterations,
        'physics_dt_s':physics_dt,'actuator_delay_s':0.02,
        'physx_enable_stabilization':args.legacy_stabilization,
        'physics_material_combine_mode':'multiply',
        'lidar_pattern':'Isaac Lab v1.1 (32 x 89 rays)',
        'action_clip':args.action_clip,
        'coordinate_convention':'world Z-up metres; quaternion wxyz; body vx vy yaw_rate',
        'forward_speed_m_s':args.forward_speed,'image_orientation':'native ROS camera, no image rotation',
        'backend':'Isaac Lab 2.x port of official Go2 controller; requires physics validation'}
    if wtw:
        from .walk_these_ways import CLIP_ACTIONS, SOURCE_COMMIT
        metadata.update(
            controller_kind='walk_these_ways_go2', policy_source_commit=SOURCE_COMMIT,
            backend='Walk These Ways Go2 published policy and actuator network in Isaac Lab',
            camera_mount_position_base_m=list(camera_mount), lidar_pattern=None,
            action_clip=CLIP_ACTIONS, actuator_delay_s=wtw.lag_substeps * physics_dt,
            wtw_profile_sha256=hashlib.sha256(args.wtw_profile.read_bytes()).hexdigest(),
            adaptation_policy_sha256=hashlib.sha256(wtw.adaptation_policy.read_bytes()).hexdigest(),
            actuator_network_sha256=hashlib.sha256(wtw.actuator_network.read_bytes()).hexdigest(),
            warmup_steps=150)
    if corridor_spec:
        metadata.update(safety_corridor=corridor_spec,corridor_prediction_horizon_s=args.corridor_horizon,
                        corridor_controller='vy=0 speed/yaw governor; measured velocity feedback; root containment guard',
                        controller_source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                                  for name in ('run.py','corridor.py','policy.py')})
    if environment_spec:
        metadata.update(environment_corridor=environment_spec,
                        environment_margin_m=environment_controller.margin,
                        stair_edge_margin_m=environment_controller.stair_margin,
                        effective_progress_recovery=recovery_config,
                        corridor_prediction_horizon_s=args.corridor_horizon,
                        corridor_controller="soft exterior edge margin on the local environment union",
                        controller_source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                                  for name in ('run.py','environment_control.py','policy.py')})
    # Keep warmup diagnostics separately, including states after failure. Never
    # label these zero-command settling motions as navigation demonstrations.
    warmup_recorder=Recorder(Path(str(output)+'_warmup'),dict(metadata,recording_kind='warmup'), background=args.stop_on_recovery)
    warmup_status='interrupted'
    position_integral = np.zeros(2)
    try:
        for warmup_index in range(150 if wtw else 100):
            if not app.is_running():
                break
            warmup_command = zero
            if wtw:
                fraction = min(1., max(0., (warmup_index - 39.) / 60.))
                controller.height_offset = (schedule["normal_offset_m"] if schedule
                                            else wtw.body_height_offset_m) * fraction
                # The released policy drifts at zero command. Hold the actual
                # start while settling, using its trained planar commands.
                measured = robot.data.root_state_w[0].cpu().numpy()
                heading = yaw(measured[3:7])
                error = np.asarray(start[:2]) - measured[:2]
                position_integral = np.clip(position_integral + .02 * error, -.10, .10)
                world_command = 2.8 * error + .8 * position_integral - .25 * measured[7:9]
                c, s = math.cos(heading), math.sin(heading)
                vx, vy = np.clip(np.array([[c, s], [-s, c]]) @ world_command, -.22, .22)
                turn = max(-.35, min(.35, 2.0 * wrap(angle - heading)))
                warmup_command = torch.tensor([[vx, vy, turn]], dtype=zero.dtype, device=sim.device)
            applied=step(warmup_command)
            angles=rpy(torch,robot.data.root_quat_w)[0]
            failed=bool(torch.any(angles[:2].abs()>0.8))
            record={'time_s':round((warmup_index+1)*0.02,6),
                    'rpy_rad':angles.cpu().tolist(),
                    'failure_reason':'excessive_tilt' if failed else None,
                    'root_state':robot.data.root_state_w[0].cpu().tolist(),
                    'joint_pos':robot.data.joint_pos[0].cpu().tolist(),
                    'joint_vel':robot.data.joint_vel[0].cpu().tolist(),
                    'command':warmup_command[0].tolist(),'action_kind':'warmup','joint_action':None,
                    'preceding_joint_action':applied}
            if wtw:
                record['wtw_behavior_command'] = controller.last_commands
            rgb,overview_rgb=None,None
            if warmup_index%5==0 or failed:
                rgb=camera.data.output['rgb'][0,:,:,:3].cpu().numpy().copy().astype(np.uint8)
                overview_rgb=overview.data.output['rgb'][0,:,:,:3].cpu().numpy().copy().astype(np.uint8)
            warmup_recorder.append(record,rgb,overview_rgb)
            if warmup_index%25==0:
                print(f'Warmup {warmup_index}: xyz={record["root_state"][:3]}',flush=True)
            if failed:
                warmup_status='warmup_failed'
                break
        else:
            warmup_status='warmup_ready'
    finally:
        warmup_recorder.finish(warmup_status)
    if warmup_status!='warmup_ready':
        print(f'Warmup status={warmup_status}; diagnostics saved to {warmup_recorder.directory}',flush=True)
        return
    # Capture one synchronized, settled rigid transform from the actual rig.
    # The actor frame may differ slightly from the nominal USD base mount.
    camera.update(0., force_recompute=True)
    calibration_root = robot.data.root_state_w[0, :7].detach().cpu().tolist()
    calibration_camera = camera.data.pos_w[0].detach().cpu().tolist()
    calibrated_mount = position_in_root(calibration_root, calibration_camera)
    print("Measured camera offset",calibrated_mount.tolist(),flush=True)
    if np.linalg.norm(calibrated_mount - np.asarray(camera_mount)) > .025:
        raise ValueError("Measured camera mount differs too far from the configured Go2 rig")
    metadata["reset_spawn_height_m"] = spawn_height
    metadata["camera_mount_position_base_m"] = list(camera_mount)
    metadata["camera_mount_calibration"] = {
        "root_pose": calibration_root,
        "camera_position_m": calibration_camera,
        "mount_position_root_m": calibrated_mount.tolist(),
    }
    print(f'Camera mount in measured root frame: {calibrated_mount.tolist()}', flush=True)
    recorder=Recorder(output,metadata,background=args.stop_on_recovery)
    if args.diagnostics:
        (output/'diagnostics').mkdir()
    index,status,previous=1,'timeout',None
    if args.stop_on_recovery:
        from ..spatial.quality import recovery_used
        recorder.metadata["stop_on_recovery"]=True
        progress_watch=ForwardProgress(route["waypoints"])
    recovery=ProgressRecovery(recovery_config)
    recovery_std=(recovery_config or {}).get('action_noise_std')
    if recovery_std is not None:
        recovery_std=torch.tensor([recovery_std],device=sim.device)
    policy_std=route.get('policy_sampling',{}).get('std')
    if policy_std is not None:
        policy_std=torch.tensor([policy_std],device=sim.device)
    stalled=0
    recovery_in_window=False
    ascent = AscentControl() if track_route and ascending else None
    lift = (LandingStepAssist([robot.body_names[i] for i in foot_indices], robot.joint_names)
            if ascent and environment_controller else None)
    physics_epoch=sim.current_time
    try:
        for k in range(math.ceil(args.seconds/0.02)):
            if not app.is_running():
                status='interrupted'; break
            root=robot.data.root_state_w[0].detach().cpu().tolist()
            physics_elapsed=sim.current_time-physics_epoch
            if abs(physics_elapsed-k*.02)>.001:
                raise RuntimeError(f'Physics clock drift: actual={physics_elapsed}, expected={k*.02}')
            speed=route_speed(root[:3],route,args.forward_speed)
            if schedule:
                posture_phase, controller.height_offset, speed = posture_command(schedule, root, speed)
            goal_region=route.get('goal_region')
            final_cell_ready=corridor_filter is None or corridor_filter.final_cell_ready(root[:3])
            at_goal=bool(final_cell_ready and goal_region
                         and all(a<=p<=b for a,p,b in zip(goal_region['min'],root[:3],goal_region['max']))
                         and (route.get('goal_yaw_rad') is None or
                              abs(wrap(route['goal_yaw_rad'] - yaw(root[3:7]))) <= GOAL_YAW_TOLERANCE_RAD))
            if environment_controller:
                feet = robot.data.body_state_w[0, foot_indices, :3].detach().cpu().numpy()
            if (not at_goal and environment_controller and ascent
                    and environment_controller.passed_switchback(root, index, clearance, feet)):
                environment_controller.short_approach = index + 2
                index += 1
            if at_goal:
                cmd,kind,index=[0.,0.,0.],'stop',len(route['waypoints'])
            else:
                cmd,kind,index=command_for(root[:3],root[3:7],route['waypoints'],index,clearance,speed,
                                           route.get('turn_threshold_rad',.6),
                                           final_waypoint_ready=final_cell_ready,
                                           goal_yaw_rad=route.get('goal_yaw_rad'), anticipate_turns=track_route)
            # Keep the run-up speed once aligned at the first incline. The
            # corner's rectangular slowdown zone can extend onto the treads.
            if (track_route and kind == 'forward' and 0 < index < len(route['waypoints'])
                    and route['waypoints'][index][2] - route['waypoints'][index-1][2] > .35
                    and abs(root[2] - clearance - start[2]) < .60):
                cmd[0] = args.forward_speed
            leaving_ascent = (track_route and 1 < index < len(route['waypoints'])
                              and route['waypoints'][index-1][2] - route['waypoints'][index-2][2] > .35
                              and abs(route['waypoints'][index-1][2] - route['waypoints'][-1][2]) < .22
                              and math.dist(root[:2], route['waypoints'][index-1][:2]) < .65)
            if leaving_ascent and kind == 'forward':
                cmd[0] = args.forward_speed
            approach = pivot = None
            if (ascent and corridor_filter and final_cell_ready and index == len(route['waypoints'])-1
                    and kind != 'stop' and abs(root[2]-clearance-route['waypoints'][-1][2]) < .22):
                approach, pivot = ascent.approach(root, route['waypoints'][-2], route['waypoints'][-1],
                                                   route.get('goal_yaw_rad'))
                if pivot is not None:
                    cmd, kind = [0., 0., pivot], 'left' if pivot > 0 else 'right'
            # At the final position command_for may still request a yaw-only
            # turn. Neither landing clearance nor recovery may advance it.
            aligning_goal = (index == len(route['waypoints']) - 1 and final_cell_ready
                             and math.dist(root[:2], route['waypoints'][-1][:2]) < .12
                             and abs(root[2] - clearance - route['waypoints'][-1][2]) < .22)
            stride = None
            if environment_controller and ascent:
                stride = environment_controller.landing_stride(
                    root[:3], yaw(root[3:7]), index, feet, cmd, aligning_goal=aligning_goal)
            recovering=False
            if index<len(route['waypoints']) and not (environment_controller and aligning_goal):
                goal=list(route['waypoints'][index]); goal[2]+=clearance
                speed_override,recovering=recovery.update(
                    k*.02,root[:3],goal,index,kind,cmd[0],
                    heading=yaw(root[3:7]) if environment_controller else None, stride=stride)
                if recovering and stride is None:
                    cmd[0]=speed_override
                    cmd[1]=recovery.config.get('lateral_speed',0.)*(1 if recovery.attempts%2 else -1)
                    cmd[2]=max(-.5,min(.5,cmd[2]+recovery.config.get('yaw_rate',0.)*(1 if recovery.attempts%2 else -1)))
            balancing = clearing = False
            if ascent and stride is None and kind == 'forward' and 0 < index < len(route['waypoints']):
                balancing = ascent.balance(root, start, route['waypoints'][index-1],
                                           route['waypoints'][index], clearance, k*.02)
                if balancing:
                    cmd[0] = min(cmd[0], .28)
                    cmd[2] *= .35
                    recovering = False
                if leaving_ascent and recovering:
                    # Reuse the existing time, progress and attempt limits.
                    cmd[0] = max(cmd[0], 0.6)
                    clearing = True
            corridor_info=None
            corridor_failed=False
            nominal_kind=kind
            if environment_controller:
                cmd, corridor_info = environment_controller.apply(
                    root[:3], yaw(root[3:7]), cmd, root[7:9], root[12], index, feet,
                    recovering=recovering, aligning_goal=aligning_goal,
                    reverse_turn=nominal_kind in ('left', 'right')
                    and recovery.attempts % 2 == 0, **({"stride": stride} if ascent else {}))
                if corridor_info['landing_crossing']:
                    recovering = clearing = corridor_info['landing_recovery']
                if kind != 'stop':
                    kind = ('forward' if cmd[0] > .03 else 'backward' if cmd[0] < -.03 else
                            ('left' if cmd[2] > 0 else 'right') if abs(cmd[2]) > .05 else 'hold')
            elif corridor_filter:
                segment = None
                if track_route and 0 < index < len(route['waypoints']) and kind != 'stop':
                    target = route['waypoints'][index]
                    origin = route['waypoints'][index-1]
                    on_ascent = target[2] - origin[2] > .35 and abs(root[2] - clearance - origin[2]) > .16
                    if leaving_ascent and math.dist(root[:2], origin[:2]) < .25 and not aligning_goal:
                        # Keep the flight tangent until the hind feet clear the last step.
                        prev = route['waypoints'][index-2]
                        segment = (prev, origin)
                    elif not aligning_goal and not on_ascent:
                        segment = (origin, target)
                    if pivot is not None:
                        segment = None
                    elif approach is not None and not aligning_goal:
                        segment = approach
                cmd, corridor_info = corridor_filter.apply(
                    root[:3], yaw(root[3:7]), cmd, root[7:9], root[12], segment=segment)
                corridor_failed=corridor_info['status'] not in ('ok','braking_fallback')
                if corridor_failed:
                    status='corridor_violation'; kind='failed'
                elif kind!='stop':
                    if math.hypot(cmd[0],cmd[1])>.03:
                        kind='forward'
                    else:
                        kind=('left' if cmd[2]>0 else 'right') if abs(cmd[2])>.05 else 'hold'
            recovery_in_window = recovery_in_window or recovering
            tilt=rpy(torch,robot.data.root_quat_w)[0,:2]
            base_force=torch.linalg.vector_norm(contacts.data.net_forces_w_history,dim=-1).max().item()
            failed=bool(torch.any(tilt.abs()>0.8)) or base_force>1.0
            if failed:
                status='fallen'; cmd,kind=[0.,0.,0.],'failed'
            obstacle_contact = passage_contacts is not None and passage_contacts.target_contact_steps > 0
            if obstacle_contact:
                status, cmd, kind = 'obstacle_contact', [0., 0., 0.], 'failed'
            posture_failed = False
            if schedule and (k == 0 or kind == 'stop') and kind != 'failed':
                expected_phase = 'approach' if k == 0 else 'exit'
                if (posture_phase != expected_phase
                        or root[2] - start[2] < schedule["min_recovered_height_m"]):
                    posture_failed = True
                    status, cmd, kind = 'posture_failed', [0., 0., 0.], 'failed'
            terminal=failed or corridor_failed or obstacle_contact or posture_failed or kind=='stop'
            rgb=None
            overview_rgb=None
            if terminal and k%5:
                sim.render()
            if k%5==0 or terminal:
                rgb=camera.data.output['rgb'][0,:,:,:3].cpu().numpy().copy().astype(np.uint8)
                overview_rgb=overview.data.output['rgb'][0,:,:,:3].cpu().numpy().copy().astype(np.uint8)
            record={'time_s':round(k*0.02,6),'root_state':root,
                'physics_time_s':physics_elapsed,
                'roll_pitch_rad':tilt.cpu().tolist(),
                'failure_reason':(('base_contact' if base_force>1.0 else 'excessive_tilt') if failed else
                                  (corridor_info['status'] if corridor_failed else
                                   'overhead_obstacle_contact' if obstacle_contact else None)),
                'joint_pos':robot.data.joint_pos[0].cpu().tolist(),
                'joint_vel':robot.data.joint_vel[0].cpu().tolist(),'command':cmd,
                'progress_recovery_active':recovering,'progress_recovery_attempt':recovery.attempts,
                'progress_recovery_total_attempts':recovery.total_attempts,
                'stochastic_recovery_active':recovering and recovery_std is not None,
                'stochastic_policy_active':policy_std is not None,
                'action_kind':kind,'waypoint_index':index,'base_contact_force_n':base_force}
            if schedule:
                record["posture_phase"] = posture_phase
                record["height_offset_command_m"] = controller.height_offset
                if posture_failed:
                    record["failure_reason"] = "posture_not_upright"
            if ascent:
                record['ascent_control'] = dict(balance=balancing, exit_recovery=clearing,
                                                 approach_offset=approach is not None,
                                                 pivot=pivot is not None, noise_suppressed=False)
            depth=None
            if rgb is not None:
                depth=camera.data.output['distance_to_image_plane'][0].detach().cpu().numpy().copy().squeeze()
                depth=np.where(np.isfinite(depth)&(depth>=.01)&(depth<=20.),depth,0).astype(np.float32)
                camera_quat=camera.data.quat_w_ros[0].detach().cpu().tolist()
                record['camera_pose']={'position_m':camera.data.pos_w[0].detach().cpu().tolist(),
                                       'orientation_wxyz':camera_quat,
                                       'convention':'ROS optical: X right, Y down, Z forward'}
                record['camera_intrinsics']=camera.data.intrinsic_matrices[0].detach().cpu().tolist()
            if corridor_info is not None:
                record['corridor']=corridor_info
                record['nominal_action_kind']=nominal_kind
            if environment_controller:
                record["foot_xyz_m"] = feet.tolist()
            if terminal:
                if not failed and not corridor_failed and not obstacle_contact and not posture_failed:
                    status = 'success'
                    if visibility_rule:
                        from PIL import Image
                        from ..observations import goal_visibility

                        buffer = camera.data
                        visible, mask = goal_visibility(
                            {"data": buffer.output[segmentation][0, :, :, 0].cpu().numpy(),
                             "info": buffer.info[0][segmentation]},
                            '/World/Building' + visibility_rule['prim_path'].removeprefix('/World'),
                            (512, 512), visibility_rule['min_pixels'])
                        Image.fromarray(mask.astype(np.uint8) * 255).save(output / 'goal_mask.png')
                        record.update(goal_mask='goal_mask.png', goal_visibility=visible)
                        recorder.metadata['goal_visibility'] = visible
                        if not visible['target_visible']:
                            status = 'goal_not_visible'
                            record.update(action_kind='failed', failure_reason='goal_not_visible')
                record['joint_action']=None
                recorder.append(record,rgb,overview_rgb,depth=depth)
                break
            command=torch.tensor([cmd],device=sim.device)
            suppress_noise = (ascent is not None and recovering and recovery_std is not None
                              and ascent.drifting(root, start, route['waypoints'][index-1],
                                                  route['waypoints'][index], corridor_info['root_slack_m'], k*.02))
            if stride is not None and recovering and recovery_std is not None:
                room = min(corridor_info['root_slack_m'], corridor_info['predicted_minimum_slack_m'])
                suppress_noise |= room < corridor_info['edge_margin_m']
            if suppress_noise:
                record['ascent_control']['noise_suppressed'] = True
            noise_std = choose_action_noise(policy_std, recovery_std, recovering and not suppress_noise)
            record['stochastic_recovery_active'] = recovering and recovery_std is not None and noise_std is recovery_std
            record['stochastic_policy_active'] = policy_std is not None and noise_std is policy_std
            assist = None
            if lift is not None:
                elapsed = None
                height = 0.
                if (recovering and stride is not None and abs(stride.heading_error) <= .95
                        and cmd[0] > .03 and max(abs(v) for v in record["roll_pitch_rad"]) < .4
                        and min(corridor_info["root_slack_m"],
                                corridor_info["predicted_minimum_slack_m"]) >= corridor_info["edge_margin_m"]):
                    height = route['waypoints'][stride.waypoint][2]
                    elapsed = max(0., k*.02 - recovery.until + recovery.config["duration_s"])
                assist = lift.command(elapsed, feet[:, 2], height, recovery.total_attempts,
                                          heading_error=stride.heading_error if stride is not None else 0.)
                if assist is not None:
                    record['front_step_assist' if assist["leg"].startswith("F") else 'rear_step_assist'] = assist
            record['joint_action']=step(command,noise_std,assist,render=(k+1)%5==0)
            record['raw_action_max_abs']=controller.last_raw_action.abs().max().item()
            if wtw:
                record['wtw_behavior_command'] = controller.last_commands
            recorder.append(record,rgb,overview_rgb,depth=depth)
            if args.stop_on_recovery and recovery_used(record):
                status="recovery_used"
                break
            if args.stop_on_recovery and progress_watch.stalled(k*.02, root, index, cmd):
                recorder.metadata["stop_reason"] = "no_forward_progress"
                status="stuck"
                break
            if args.diagnostics and (k%50==0 or record['raw_action_max_abs']>6):
                # Distinguish the policy input from the post-action sensor/body state.
                np.savez_compressed(output/'diagnostics'/f'{k:06d}.npz',
                    policy_input_time_s=k*0.02,
                    time_s=(k+1)*0.02,
                    height_map=controller.last_height_map.cpu().numpy(),
                    policy_observation=controller.last_observation.cpu().numpy(),
                    raw_action=controller.last_raw_action.cpu().numpy(),
                    policy_mean_action=controller.last_mean_action.cpu().numpy(),
                    ray_hits_w=lidar.data.ray_hits_w.cpu().numpy(),
                    sensor_pos_w=lidar.data.pos_w.cpu().numpy(),
                    body_names=np.asarray(robot.body_names),
                    body_state_w=robot.data.body_state_w.cpu().numpy(),
                    foot_names=np.asarray(foot_contacts.body_names),
                    foot_contact_forces_w=foot_contacts.data.net_forces_w.cpu().numpy())
            # No-progress timeout uses one-second windows, including vertical motion.
            if k%50==0:
                if previous is not None and math.dist(previous[:3],root[:3])<0.02 and abs(wrap(yaw(root[3:7])-previous[3]))<0.03:
                    stalled+=1
                else:
                    stalled=0
                previous=root[:3]+[yaw(root[3:7])]
                if recovery_in_window:
                    stalled=0
                recovery_in_window=False
                if stalled>=5:
                    status='stuck'; break
                print(f't={k*0.02:.1f}s waypoint={index} xyz={root[:3]}',flush=True)
    except KeyboardInterrupt:
        status='interrupted'
    except BaseException:
        status='error'
        raise
    finally:
        if passage_contacts is not None:
            recorder.metadata["overhead_contact_report"] = {
                "source": "PhysX filtered contact forces", "target_path": passage_contacts.target,
                "robot_environment_contact_updates": passage_contacts.robot_contact_updates,
                "target_contact_steps": passage_contacts.target_contact_steps,
                "max_target_contact_force_n": passage_contacts.max_target_force,
                "watched_robot_bodies": passage_contacts.bodies,
                "target_colliders": passage_contacts.filter_paths}
        recorder.finish(status)
        print(f'Episode status={status}; saved to {output}',flush=True)


if __name__=='__main__':
    main()
