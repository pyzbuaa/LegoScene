"""Simulator interface for Teddy-Liao's released Walk These Ways Go2 policy.

The observation, action and actuator conventions follow the published Go2
checkpoint and training configuration. Upstream source and weights retain
their repository license. No deployment SDK or robot network is used here.
"""
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path


JOINT_ORDER = tuple(f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
                    for joint in ("hip", "thigh", "calf"))
OBS_DIM = 70
HISTORY_FRAMES = 30
POLICY_DT = .02
MOTOR_DT = .005
CLIP_ACTIONS = 10.
COMMAND_SCALES = (2., 2., .25, 2., 1., 1., 1., 1., 1., .15, .3, .3, 1., 1., 1.)
CAMERA_MOUNT_M = (.36, 0., .055)
SOURCE_COMMIT = "d00320778c61567379b4a304047955c0c0dcae43"
DEFAULT_JOINT_POS = {name: ({"hip": .1 if name[1] == "L" else -.1,
                           "thigh": .8 if name[0] == "F" else 1.,
                           "calf": -1.5}[name.split("_")[1]])
                     for name in JOINT_ORDER}


@dataclass(frozen=True)
class WalkTheseWaysProfile:
    adaptation_policy: Path
    actuator_network: Path
    body_height_offset_m: float = -.14
    frequency_hz: float = 2.5
    footswing_height_m: float = .04
    stance_width_m: float = .26
    stance_length_m: float = .4
    gait: str = "trot"
    lag_substeps: int = 6

    def __post_init__(self):
        commands = {
            "body_height_offset_m": (-.25, .15),
            "frequency_hz": (2., 4.),
            "footswing_height_m": (.03, .35),
            "stance_width_m": (.1, .45),
            "stance_length_m": (.35, .45),
        }
        for key, (low, high) in commands.items():
            if not low <= getattr(self, key) <= high:
                raise ValueError(f"WTW {key} must be within the training range [{low}, {high}]")
        if self.gait not in {"trot", "pace", "pronk", "bound"}:
            raise ValueError("Unknown WTW gait")
        if type(self.lag_substeps) != int or not 0 <= self.lag_substeps <= 6:
            raise ValueError("WTW lag must be in [0, 6] physics steps")
        for path in (self.adaptation_policy, self.actuator_network):
            if not path.is_file():
                raise ValueError(f"Missing released WTW asset: {path}")

    @classmethod
    def load(cls, filename):
        filename = Path(filename).resolve()
        fields = json.loads(filename.read_text())
        for name in ("adaptation_policy", "actuator_network"):
            fields[name] = (filename.parent / fields[name]).resolve()
        return cls(**fields)


class WalkTheseWaysGo2:
    """Policy, joint order conversion and the released torque network."""

    uses_lidar = False
    observation_dim = OBS_DIM * HISTORY_FRAMES

    def __init__(self, torch, robot, body_policy, profile):
        self.torch = torch
        self.robot = robot
        self.profile = profile
        device = robot.device
        self.body = torch.jit.load(str(body_policy), map_location=device).eval()
        self.adapt = torch.jit.load(str(profile.adaptation_policy), map_location=device).eval()
        self.motor = torch.jit.load(str(profile.actuator_network), map_location=device).eval()
        self.policy_indices = [robot.joint_names.index(name) for name in JOINT_ORDER]
        self.robot_indices = [JOINT_ORDER.index(name) for name in robot.joint_names]
        self.default_policy_pos = torch.tensor([DEFAULT_JOINT_POS[name] for name in JOINT_ORDER], device=device)
        self.action_scale = torch.tensor([.125 if "_hip_" in name else .25 for name in JOINT_ORDER], device=device)
        self.effort_limits = torch.tensor([35.55 if "_calf_" in name else 23.7 for name in robot.joint_names],
                                          device=device)
        self.history = torch.zeros((1, self.observation_dim), device=device)
        self.last_action = torch.zeros((1, 12), device=device)
        self.previous_action = self.last_action.clone()
        self.desired_pos = robot.data.default_joint_pos.clone()
        zeros = torch.zeros_like(self.desired_pos)
        self.delay = deque([self.desired_pos] * (profile.lag_substeps + 1), maxlen=profile.lag_substeps + 1)
        self.errors = deque([zeros] * 3, maxlen=3)
        self.velocities = deque([zeros] * 3, maxlen=3)
        self.phase = 0.
        self.height_offset = profile.body_height_offset_m
        self.command_scales = torch.tensor([COMMAND_SCALES], device=device)

    def act(self, velocity):
        phase, offset, bound = {
            "trot": (.5, 0., 0.), "pace": (0., 0., .5), "pronk": (0., 0., 0.), "bound": (0., .5, 0.)
        }[self.profile.gait]
        trailing = [self.height_offset, self.profile.frequency_hz, phase, offset, bound, .5,
                    self.profile.footswing_height_m, 0., 0., self.profile.stance_width_m,
                    self.profile.stance_length_m, 0.]
        commands = self.torch.cat((velocity, velocity.new_tensor([trailing])), dim=1)
        foot_phase = [self.phase + shift for shift in (phase + offset + bound, offset, bound, phase)]
        clocks = velocity.new_tensor([[math.sin(2. * math.pi * f) for f in foot_phase]])
        data = self.robot.data
        observation = self.torch.cat((
            data.projected_gravity_b, commands * self.command_scales,
            data.joint_pos[:, self.policy_indices] - self.default_policy_pos,
            data.joint_vel[:, self.policy_indices] * .05, self.last_action, self.previous_action, clocks,
        ), dim=1).clamp(-100., 100.)
        if observation.shape != (1, OBS_DIM) or not self.torch.isfinite(observation).all():
            raise ValueError("Invalid WTW Go2 observation")
        self.history = self.torch.cat((self.history[:, OBS_DIM:], observation), dim=1)
        latent = self.adapt(self.history)
        raw = self.body(self.torch.cat((self.history, latent), dim=1))
        if raw.shape != (1, 12) or not self.torch.isfinite(raw).all():
            raise ValueError("Invalid WTW Go2 action")
        self.last_raw_action = raw
        self.previous_action, self.last_action = self.last_action, raw.clamp(-CLIP_ACTIONS, CLIP_ACTIONS)
        self.last_commands = commands[0].tolist()
        desired = self.default_policy_pos + self.last_action * self.action_scale
        self.desired_pos = desired[:, self.robot_indices]
        self.phase = (self.phase + self.profile.frequency_hz * POLICY_DT) % 1.
        return self.last_action[:, self.robot_indices]

    def apply_effort(self):
        """Run the trained actuator each physics substep, including target delay."""
        data = self.robot.data
        self.delay.append(self.desired_pos)
        self.errors.append(data.joint_pos - self.delay[0])
        self.velocities.append(data.joint_vel.clone())
        observations = self.torch.stack((*reversed(self.errors), *reversed(self.velocities)), dim=-1)
        effort = self.motor(observations.reshape(-1, 6)).reshape_as(self.desired_pos)
        self.robot.set_joint_effort_target(effort.clamp(-self.effort_limits, self.effort_limits))


class PassageContacts:
    """Table-filtered PhysX contact forces for every robot rigid body."""

    def __init__(self, sim_stage, source_prim_path):
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from pxr import Usd, UsdPhysics

        self.target = "/World/Building" + source_prim_path.removeprefix("/World")
        target_prim = sim_stage.GetPrimAtPath(self.target)
        if not target_prim:
            raise ValueError(f"Overhead collider is missing at runtime: {self.target}")
        self.filter_paths = [str(prim.GetPath()) for prim in Usd.PrimRange(target_prim, Usd.TraverseInstanceProxies())
                             if prim.HasAPI(UsdPhysics.CollisionAPI)
                             and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False]
        self.bodies = [str(prim.GetPath())
                       for prim in Usd.PrimRange(sim_stage.GetPrimAtPath("/World/Robot"))
                       if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
        if not self.bodies or not self.filter_paths:
            raise ValueError("Passage requires robot rigid bodies and enabled obstacle colliders")
        # Isaac Lab filtering is one body against many target shapes.
        self.sensors = [ContactSensor(ContactSensorCfg(
            prim_path=body, filter_prim_paths_expr=self.filter_paths, update_period=0.,
            history_length=0, max_contact_data_count_per_prim=32)) for body in self.bodies]
        self.robot_contact_updates = 0
        self.target_contact_steps = 0
        self.max_target_force = 0.

    def reset(self):
        for sensor in self.sensors:
            sensor.reset()

    def update(self, dt):
        import torch

        target_forces = []
        net_forces = []
        for sensor in self.sensors:
            sensor.update(dt)
            data = sensor.data
            if data.force_matrix_w is None or data.force_matrix_w.shape[-2] != len(self.filter_paths):
                raise RuntimeError("The filtered contact sensor did not bind the table's collision shapes")
            target_forces.append(data.force_matrix_w.reshape(-1, 3))
            net_forces.append(data.net_forces_w.reshape(-1, 3))
        maximum = torch.linalg.vector_norm(torch.cat(target_forces), dim=-1).max().item()
        if not math.isfinite(maximum):
            raise RuntimeError("Nonfinite table contact force")
        self.max_target_force = max(self.max_target_force, maximum)
        self.target_contact_steps += int(maximum > .1)
        self.robot_contact_updates += int(torch.linalg.vector_norm(
            torch.cat(net_forces), dim=-1).max().item() > 1.)
