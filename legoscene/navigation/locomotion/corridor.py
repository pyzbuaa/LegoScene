"""Convex root-position corridors and a CPU velocity filter for the Go2 bridge.

The filter uses a terrain-tangent kinematic prediction, not a dynamics guarantee.
The unchanged learned locomotion policy still receives body [vx, vy, yaw_rate].
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def scene_layers(path):
    """Enumerate and hash composed local layers during the CPU build stage."""
    from pxr import Usd
    stage = Usd.Stage.Open(str(path))
    layers = []
    for layer in stage.GetUsedLayers():
        if layer.anonymous:
            continue
        local = Path(layer.realPath)
        if not local.is_file():
            raise ValueError(f'Corridor certification requires a local USD layer: {layer.identifier}')
        layers.append((str(local.resolve()), hashlib.sha256(local.read_bytes()).hexdigest()))
    return sorted(layers)


def scene_digest(path):
    return hashlib.sha256(json.dumps(scene_layers(path)).encode()).hexdigest()


def contains(cell, position, tolerance=1e-7):
    return bool(np.all(np.asarray(cell['A']) @ np.asarray(position) <= np.asarray(cell['b']) + tolerance))


def geometry_digest(spec):
    payload={key:spec[key] for key in ('scene_composition_sha256','cells',
                                     'body_proxy_half_extent_m','additional_clearance_m')}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()


def slack(cell, position):
    a = np.asarray(cell['A'], dtype=float)
    return float(np.min((np.asarray(cell['b']) - a @ position) / np.linalg.norm(a, axis=1)))


def validate(spec):
    from scipy.optimize import linprog
    if spec.get('schema_version') != 1 or spec.get('position_frame') != 'world_root_xyz_metres':
        raise ValueError('Unsupported corridor schema or coordinate frame')
    cells = spec.get('cells', [])
    if not cells:
        raise ValueError('An ordered nonempty corridor is required')
    if len({c['id'] for c in cells}) != len(cells):
        raise ValueError('Duplicate corridor IDs')
    for cell in cells:
        a, b = np.asarray(cell['A'], float), np.asarray(cell['b'], float)
        vertices = np.asarray(cell['vertices'], float)
        gradient = np.asarray(cell['terrain_gradient_xy'], float)
        if a.ndim != 2 or a.shape[1] != 3 or b.shape != (len(a),) or len(a) < 4:
            raise ValueError('Each cell requires A[m,3], b[m]')
        if vertices.shape != (8, 3) or gradient.shape != (2,):
            raise ValueError('Each prism requires 8 vertices and a terrain gradient')
        if not all(np.isfinite(x).all() for x in (a, b, vertices, gradient)) or np.any(np.linalg.norm(a, axis=1) == 0):
            raise ValueError('Nonfinite or zero-normal corridor constraint')
        if np.any(a @ vertices.T > b[:, None] + 1e-6):
            raise ValueError('Vertices disagree with halfspaces')
        start = cell.get('reference_start_ground_xyz_m')
        end = cell.get('reference_end_ground_xyz_m')
        if start is not None or end is not None:
            reference = np.asarray([start, end], float)
            if (reference.shape != (2, 3) or not np.isfinite(reference).all()
                    or np.linalg.norm(reference[1, :2] - reference[0, :2]) < 1e-6):
                raise ValueError('Corridor reference needs two distinct finite ground XYZ points')
            root = reference.copy()
            root[:, 2] += np.mean(cell['root_height_band_m'])
            if np.any(a @ root.T > b[:, None] + 1e-6):
                raise ValueError('Corridor reference is outside its certified volume')
        # A bounded, full-dimensional root-position volume is mandatory.
        norms = np.linalg.norm(a, axis=1)
        result = linprog([0, 0, 0, -1], A_ub=np.c_[a, norms], b_ub=b,
                         bounds=[(None, None)] * 3 + [(0, None)], method='highs')
        if not result.success or result.x[3] <= 1e-5:
            raise ValueError('Empty, degenerate or unbounded corridor')
    for first, second in zip(cells, cells[1:]):
        a = np.r_[first['A'], second['A']]
        b = np.r_[first['b'], second['b']]
        result = linprog([0, 0, 0, -1], A_ub=np.c_[a, np.linalg.norm(a, axis=1)], b_ub=b,
                         bounds=[(None, None)] * 3 + [(0, None)], method='highs')
        if not result.success or result.x[3] < 0.005:
            raise ValueError(f'Corridor cells do not overlap with positive volume: {first["id"]}, {second["id"]}')
    return spec


def load_corridor(path, scene=None, route=None):
    spec = validate(json.loads(Path(path).read_text()))
    certification = spec.get('static_geometry_check', {})
    if not certification.get('passed') or certification.get('collision_count') != 0:
        raise ValueError('Refusing an uncertified corridor')
    if certification.get('corridor_geometry_sha256') != geometry_digest(spec):
        raise ValueError('Corridor geometry changed after the collision check; rebuild it')
    if scene is not None:
        # The simulator's pxr module is only available AFTER AppLauncher. Verify
        # the build-time layer manifest here without importing or starting Isaac.
        layers=spec.get('scene_layers_sha256',[])
        if (Path(scene).resolve()!=Path(spec['scene']).resolve() or not layers or
            hashlib.sha256(json.dumps(layers).encode()).hexdigest()!=spec['scene_composition_sha256'] or
            str(Path(scene).resolve()) not in [entry[0] for entry in layers]):
            raise ValueError('Corridor belongs to different or changed scene geometry')
        for filename,expected in layers:
            path=Path(filename)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Corridor scene layer changed: {filename}')
    if route is not None:
        signature = hashlib.sha256(json.dumps(route['waypoints'], sort_keys=True).encode()).hexdigest()
        if signature != spec['route_waypoints_sha256']:
            raise ValueError('Corridor belongs to another route')
        start = list(route['waypoints'][0]); start[2] += route['root_clearance_m']
        if not contains(spec['cells'][0], start):
            raise ValueError('Route spawn is outside the first corridor cell')
    return spec


def project_velocity(desired, a, b):
    """Exact Euclidean projection onto a bounded 2-D halfspace intersection."""
    desired, a, b = np.asarray(desired, float), np.asarray(a, float), np.asarray(b, float)
    if not all(np.isfinite(x).all() for x in (desired, a, b)):
        return None
    candidates = []
    if np.all(a @ desired <= b + 1e-10):
        return desired
    for normal, bound in zip(a, b):
        norm2 = normal @ normal
        if norm2 > 1e-14:
            candidates.append(desired - normal * ((normal @ desired - bound) / norm2))
    for i in range(len(a)):
        for j in range(i):
            matrix = a[[i, j]]
            if abs(np.linalg.det(matrix)) > 1e-12:
                candidates.append(np.linalg.solve(matrix, b[[i, j]]))
    feasible = [v for v in candidates if np.all(a @ v <= b + 1e-9)]
    return min(feasible, key=lambda v: float(np.sum((v - desired)**2))) if feasible else None


def reference_center_xy(cell, position):
    start = cell.get('reference_start_ground_xyz_m')
    end = cell.get('reference_end_ground_xyz_m')
    if start is None or end is None:
        return np.mean(cell['vertices'], axis=0)[:2]
    start, end = np.asarray(start, float)[:2], np.asarray(end, float)[:2]
    delta = end - start
    along = float(np.clip((np.asarray(position)[:2] - start) @ delta / (delta @ delta), 0., 1.))
    return start + along * delta


class CorridorFilter:
    def __init__(self, spec, horizon_s=0.4):
        self.spec = validate(spec)
        if not math.isfinite(horizon_s) or horizon_s <= 0:
            raise ValueError('The prediction horizon must be positive')
        self.horizon = horizon_s
        self.index = 0
        self.filtered_velocity=None
        self.previous_turn=0.

    def _index_at(self, position):
        cells = self.spec['cells']
        index = self.index
        # Advance only through the next cell and a real 3-D overlap.
        while index + 1 < len(cells) and contains(cells[index], position) and contains(cells[index + 1], position):
            index += 1
        return index

    def final_cell_ready(self, position):
        """Check whether the measured root can finish the ordered corridor this step."""
        cells = self.spec['cells']
        return contains(cells[-1], position) and self._index_at(position) == len(cells) - 1

    def apply(self, position, heading, command, velocity_world=None, yaw_rate=0., *, segment=None):
        position = np.asarray(position, float)
        command = np.asarray(command, float)
        if position.shape != (3,) or command.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(command).all() or not math.isfinite(heading):
            raise ValueError('Finite root pose and 3-D velocity command required')
        cells = self.spec['cells']
        self.index = self._index_at(position)
        cell = cells[self.index]
        guard_cells=cells[max(0,self.index-1):min(len(cells),self.index+2)]
        union_inside=any(contains(c,position) for c in guard_cells)
        info = {'cell_id': cell['id'], 'cell_index': self.index,
                'root_slack_m': max(slack(c,position) for c in guard_cells), 'inside': union_inside,
                'active_cell_inside':contains(cell,position),
                'containing_cell_ids':[c['id'] for c in guard_cells if contains(c,position)],
                'guard_cell_ids':[c['id'] for c in guard_cells],
                'nominal_command': command.tolist(), 'prediction_horizon_s': self.horizon}
        if not info['inside']:
            info.update(status='outside_corridor', filtered=True)
            return [0., 0., 0.], info
        c, s = math.cos(heading), math.sin(heading)
        rotation = np.array([[c, -s], [s, c]])
        measured=np.zeros(2) if velocity_world is None else np.asarray(velocity_world,float)
        if measured.shape!=(2,) or not np.isfinite(measured).all():
            raise ValueError('Finite measured world XY velocity required')
        if segment is not None and velocity_world is not None:
            return self._track_segment(position, heading, command, measured, yaw_rate, segment, cell, info)
        desired_world=rotation@command[:2]
        preferred_world=desired_world.copy()
        vertices=np.asarray(cell['vertices'])
        width=np.ptp(vertices[:,:2],axis=0)
        center=reference_center_xy(cell, position)
        # Stabilize transverse motion inside narrow cells. Preserve longitudinal
        # intent so a platform does not attract the robot away from its exit.
        for axis in range(2):
            if width[axis]<.6 and abs(desired_world[axis])<max(.08,.3*np.linalg.norm(desired_world)):
                preferred_world[axis]=np.clip(1.2*(center[axis]-position[axis])-.45*measured[axis],-.15,.15)
        preferred_body=rotation.T@preferred_world
        if velocity_world is not None:
            self.filtered_velocity=measured.copy() if self.filtered_velocity is None else .92*self.filtered_velocity+.08*measured
            return self._nonholonomic(position,heading,command,measured,preferred_world,cell,info,yaw_rate)
        a, b = np.asarray(cell['A'], float), np.asarray(cell['b'], float)
        tangent = np.vstack([np.eye(2), cell['terrain_gradient_xy']])
        constraints = self.horizon * a @ tangent @ rotation
        bounds = b - a @ position
        # Body-frame Go2 limits, including commands introduced by recovery logic.
        constraints = np.r_[constraints, [[1, 0], [-1, 0], [0, 1], [0, -1]]]
        bounds = np.r_[bounds, [1., .5, .2, .2]]
        filtered = project_velocity(preferred_body, constraints, bounds)
        if filtered is None:
            info.update(status='no_feasible_velocity', filtered=True)
            return [0., 0., 0.], info
        result = [float(filtered[0]), float(filtered[1]), float(np.clip(command[2], -.5, .5))]
        predicted = position + self.horizon * tangent @ rotation @ filtered
        info.update(status='ok', filtered=bool(np.linalg.norm(np.asarray(result) - command) > 1e-7),
                    measured_world_xy_m_s=measured.tolist(),preferred_world_xy_m_s=preferred_world.tolist(),
                    predicted_root_xyz=predicted.tolist(), predicted_inside=contains(cell, predicted, 1e-6))
        return result, info

    def _nonholonomic(self,position,heading,command,measured,preferred_world,cell,info,yaw_rate):
        """The bundled Go2 checkpoint trained vy=0: steer and brake instead of strafing."""
        vertices=np.asarray(cell['vertices']);width=np.ptp(vertices[:,:2],axis=0)
        center=reference_center_xy(cell, position)
        desired_world=np.array([[math.cos(heading),-math.sin(heading)],
                                [math.sin(heading),math.cos(heading)]])@command[:2]
        for axis in range(2):
            if width[axis]<.6 and abs(desired_world[axis])<max(.08,.3*np.linalg.norm(desired_world)):
                preferred_world[axis]=np.clip(.7*(center[axis]-position[axis])-.6*self.filtered_velocity[axis],-.12,.12)
        norm=np.linalg.norm(preferred_world)
        target_heading=math.atan2(preferred_world[1],preferred_world[0]) if norm>.02 and command[0]>.02 else heading
        angle=math.atan2(math.sin(target_heading-heading),math.cos(target_heading-heading))
        steering=float(np.clip(command[2]+2.5*angle,-.5,.5)) if command[0]>.02 else float(np.clip(command[2],-.5,.5))
        speeds=[float(command[0]*scale) for scale in (1.,.8,.6,.4,.2,0.)] if command[0]>.02 else [0.]
        turn_low,turn_high=max(-.5,self.previous_turn-.03),min(.5,self.previous_turn+.03)
        turns=sorted(set(float(np.clip(w,turn_low,turn_high)) for w in
                         [steering,command[2],0.,turn_low,turn_high]))
        turns=sorted(set(turns+[float(np.clip(command[2],-.5,.5))]))
        tangent=np.vstack([np.eye(2),cell['terrain_gradient_xy']])
        a,b=np.asarray(cell['A']),np.asarray(cell['b'])
        norms=np.linalg.norm(a,axis=1)
        guards=[(np.asarray(c['A']),np.asarray(c['b']),np.linalg.norm(c['A'],axis=1))
                for c in self.spec['cells'][max(0,self.index-1):min(len(self.spec['cells']),self.index+2)]]
        def union_slack(p):
            return max(float(np.min((cb-ca@p)/cn)) for ca,cb,cn in guards)
        horizon=max(.6,self.horizon)
        best=None
        for speed in speeds:
            for turn in turns:
                p=position.copy();theta=heading;omega=yaw_rate;velocity=measured.copy();minimum=float('inf')
                feasible=True
                for step in range(12):
                    dt=horizon/12
                    omega+=min(1.,dt/.2)*(turn-omega)
                    theta+=omega*dt
                    target=np.array([math.cos(theta),math.sin(theta)])*speed
                    velocity+=min(1.,dt/.15)*(target-velocity)
                    p+=dt*tangent@velocity
                    margin=union_slack(p)
                    minimum=min(minimum,float(margin))
                    if margin < -1e-7:
                        feasible=False;break
                if not feasible:continue
                # Legacy controller for routes without segment tracking.
                cost=4*(speed-command[0])**2+.25*(turn-command[2])**2
                if best is None or cost<best[0]:best=(cost,speed,turn,p,minimum)
        if best is None:
            info.update(status='braking_fallback',filtered=True,controller='vy_zero_unicycle_governor',
                        predicted_inside=False,prediction_horizon_s=horizon,
                        measured_world_xy_m_s=measured.tolist())
            return [0.,0.,0.],info
        _,speed,turn,p,minimum=best
        self.previous_turn=turn
        result=[speed,0.,turn]
        info.update(status='ok',filtered=bool(np.linalg.norm(np.asarray(result)-command)>1e-7),
                    measured_world_xy_m_s=measured.tolist(),preferred_world_xy_m_s=preferred_world.tolist(),
                    predicted_root_xyz=p.tolist(),predicted_inside=union_slack(p)>=-1e-6,
                    predicted_minimum_slack_m=minimum,prediction_horizon_s=horizon,
                    controller='vy_zero_unicycle_governor')
        return result,info

    def _track_segment(self, position, heading, command, measured, yaw_rate, segment, cell, info):
        """Track the commanded leg, which can differ from the first overlapping prism."""
        start, end = np.asarray(segment, dtype=float)
        delta = end[:2] - start[:2]
        length = np.linalg.norm(delta)
        if length < 1e-6:
            raise ValueError("A reference segment must have a horizontal direction")
        direction = delta / length
        normal = np.array([-direction[1], direction[0]])
        cross = float(normal @ (position[:2] - start[:2]))
        remaining = float(direction @ (end[:2] - position[:2]))
        tangent_yaw = math.atan2(direction[1], direction[0])
        offset = math.atan2(cross, .33)
        error = math.remainder(tangent_yaw - offset - heading, 2 * math.pi)
        # Align before reaccelerating. Forward inertia otherwise carries Go2
        # across the narrow outgoing leg while it is still turning.
        speed = float(command[0]) if abs(error) < .16 else 0.
        steering = float(np.clip(3.4 * error, -.5, .5))
        if speed == 0. and abs(error) > .11:
            steering = math.copysign(max(.30, abs(steering)), error)
        info.update(cross_track_m=cross, heading_error_rad=error,
                    remaining_along_m=remaining, controller='go2_segment_tracker')
        # Evaluate all unicycle candidates together. Turn and velocity lag
        # include the zero-speed candidate, which still drifts under braking.
        horizon = max(.6, self.horizon)
        dt = horizon / 12
        speeds = np.array([speed, .75*speed, .5*speed, .25*speed, 0.]) if speed else np.zeros(1)
        turns = np.unique(np.clip([steering, steering-.13, steering+.13, -.5, .5, 0.], -.5, .5))
        v, w = (x.ravel() for x in np.meshgrid(speeds, turns))
        decay = (1. - min(1., dt/.2)) ** np.arange(1, 13)
        omega = w[:, None] + (yaw_rate - w[:, None]) * decay
        theta = heading + dt * omega.cumsum(axis=1)
        velocity = v[:, None, None] * np.stack((np.cos(theta), np.sin(theta)), axis=-1)
        previous = measured
        for k in range(12):
            velocity[:, k] = previous + min(1., dt/.15) * (velocity[:, k] - previous)
            previous = velocity[:, k]
        displacement = dt * velocity.cumsum(axis=1)
        tangent = np.vstack([np.eye(2), cell['terrain_gradient_xy']])
        points = position + displacement @ tangent.T
        margins = []
        for guard in self.spec['cells'][max(0, self.index-1):self.index+2]:
            a = np.asarray(guard['A'])
            margins.append(((guard['b'] - points @ a.T) / np.linalg.norm(a, axis=1)).min(axis=-1))
        union = np.maximum.reduce(margins)
        minimum = union.min(axis=1)
        cost = 4 * (v-speed)**2 + .25 * (w-steering)**2
        cost += 150. * np.maximum(0., .02 - minimum)**2
        cost[minimum < -1e-7] = np.inf
        best = int(cost.argmin())
        info.update(prediction_horizon_s=horizon, measured_world_xy_m_s=measured.tolist())
        if not np.isfinite(cost[best]):
            info.update(status='braking_fallback', filtered=True, predicted_inside=False)
            return [0., 0., 0.], info
        result = [float(v[best]), 0., float(w[best])]
        self.previous_turn = result[2]
        info.update(status='ok', filtered=bool(np.linalg.norm(command-result) > 1e-7),
                    predicted_root_xyz=points[best, -1].tolist(), predicted_inside=True,
                    predicted_minimum_slack_m=float(minimum[best]))
        return result, info
