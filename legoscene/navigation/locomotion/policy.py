"""NaVILA-Bench Go2 policy observations, ported to Isaac Lab 2.x.

Source: yang-zj1026/NaVILA-Bench, MIT license, commit
e9d2db12ce5788c0f987d734c0094100b6bc0d3a; vlnce/mdp/observations.py.
Both policies use 45-dimensional proprioception and 9-frame history. The
vision policy additionally uses the original 459-cell lidar map; the base
policy does not consume lidar. Neither checkpoint is modified here.
"""


def legacy_lidar_pattern(cfg, device):
    """Isaac Lab v1.1 angular sampling used to train the bundled checkpoint.

    v2.x added one horizontal sample before dropping the 360-degree endpoint.
    Preserve the original 32 x 89 rays instead of silently using 32 x 90.
    """
    import math
    import torch
    vertical=torch.linspace(*cfg.vertical_fov_range,cfg.channels)
    count=math.ceil((cfg.horizontal_fov_range[1]-cfg.horizontal_fov_range[0])/cfg.horizontal_res)
    horizontal=torch.linspace(*cfg.horizontal_fov_range,count)
    if abs(abs(cfg.horizontal_fov_range[1]-cfg.horizontal_fov_range[0])-360.)<1e-6:
        horizontal=horizontal[:-1]
    v,h=torch.meshgrid(torch.deg2rad(vertical),torch.deg2rad(horizontal),indexing='ij')
    directions=torch.stack((torch.cos(v)*torch.cos(h),torch.cos(v)*torch.sin(h),torch.sin(v)),dim=-1).reshape(-1,3).to(device)
    return torch.zeros_like(directions),directions


def rpy(torch, quat):
    w, x, y, z = quat.unbind(-1)
    return torch.stack((torch.atan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                        torch.asin((2*(w*y-z*x)).clamp(-1,1)),
                        torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))), dim=-1)


def height_map(torch, math_utils, robot_quat, sensor):
    hit = sensor.data.ray_hits_w-sensor.data.pos_w.unsqueeze(1)
    hit = torch.nan_to_num(hit, nan=0.0, posinf=0.0, neginf=0.0)
    shape = hit.shape
    fixed = torch.tensor([-0.131,0.,-0.991,0.], device=hit.device).expand(shape[0],-1)
    rotation = math_utils.quat_mul(robot_quat, fixed)
    rotation = rotation[:,None,:].expand(-1,shape[1],-1).reshape(-1,4)
    hit = math_utils.quat_apply_inverse(rotation, hit.reshape(-1,3)).reshape(shape)
    xb = torch.arange(-0.8,0.2+1e-9,0.06,device=hit.device)
    yb = torch.arange(-0.8,0.8+1e-9,0.06,device=hit.device)
    x,y,z = hit.unbind(-1)
    valid=(x > -0.8)&(x <= 0.2+1e-9)&(y > -0.8)&(y <= 0.8+1e-9)&(z >= 0)&(z <= 5)
    xi=torch.bucketize(x[valid],xb)-1
    yi=torch.bucketize(y[valid],yb)-1
    batch=torch.arange(shape[0],device=hit.device)[:,None].expand_as(valid)[valid]
    indices=batch*len(xb)*len(yb)+xi*len(yb)+yi
    grid=torch.full((shape[0]*len(xb)*len(yb),),float('inf'),device=hit.device)
    grid.scatter_reduce_(0,indices,z[valid],reduce='amin')
    grid=torch.where((grid < 0.05)|torch.isinf(grid),0.,grid)
    return torch.nn.functional.max_pool2d(grid.reshape(shape[0],len(xb),len(yb)),3,1,1).reshape(shape[0],-1).clamp(-10,10)


class Go2Policy:
    def __init__(self, torch, math_utils, robot, lidar, checkpoint, action_clip=20., sampling_seed=17):
        self.torch, self.math, self.robot, self.lidar = torch,math_utils,robot,lidar
        self.network=torch.jit.load(str(checkpoint),map_location=robot.device).eval()
        self.observation_dim=self.network.state_dict()['actor.0.weight'].shape[1]
        if self.observation_dim not in (450,909):
            raise ValueError('Expected a Go2 base (450) or vision (909) policy')
        self.uses_lidar=self.observation_dim==909
        self.history=torch.zeros(1,9,45,device=robot.device)
        self.last_action=torch.zeros(1,12,device=robot.device)
        self.action_clip=action_clip
        self.recovery_generator=torch.Generator(device=robot.device).manual_seed(sampling_seed)
        if robot.num_joints != 12:
            raise ValueError('Official policy requires the 12-joint Go2 articulation')

    def proprio(self, command):
        d=self.robot.data
        return self.torch.cat((d.root_ang_vel_b,rpy(self.torch,d.root_quat_w),command,
                              d.joint_pos-d.default_joint_pos,d.joint_vel-d.default_joint_vel,
                              self.last_action),dim=1)

    def act(self, command, noise_std=None):
        self.history[:,-1,6:9]=command
        self.last_height_map=(height_map(self.torch,self.math,self.robot.data.root_quat_w,self.lidar)
                              if self.uses_lidar else self.torch.empty(1,0,device=self.robot.device))
        obs=self.torch.cat((self.proprio(command),
            self.last_height_map,
            self.history.reshape(1,-1)),dim=1)
        if obs.shape != (1,self.observation_dim) or not self.torch.isfinite(obs).all():
            raise ValueError('Invalid official Go2 policy observation')
        self.last_observation=obs
        self.last_mean_action=self.network(obs)
        self.last_raw_action=self.last_mean_action
        if noise_std is not None:
            self.last_raw_action=self.last_mean_action+self.torch.randn(
                self.last_mean_action.shape,device=self.robot.device,
                generator=self.recovery_generator)*noise_std
        self.last_action=self.last_raw_action.clamp(-self.action_clip,self.action_clip)
        return self.last_action

    def after_step(self, command):
        self.history=self.torch.cat((self.history[:,1:],self.proprio(command).unsqueeze(1)),dim=1)
