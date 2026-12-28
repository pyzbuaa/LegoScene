"""Follow a route inside the union of supported environmental free space."""

from collections import defaultdict
from functools import lru_cache
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import shapely
from shapely.geometry import Polygon

from ..spatial.environment import EPS, composition_digest, route_digest, support_layers, validate_environment
from ..spatial.io import read, verify_files


DEFAULT_MARGIN_M = .05
DEFAULT_STAIR_EDGE_MARGIN_M = .10
LEVEL_TOLERANCE_M = .015
STAIR_GRADE = .10
_DETECT_STRIDE = object()


class LandingStride(NamedTuple):
    """A pending step onto a supported landing, before any recovery command."""
    waypoint: int
    remaining_m: float
    heading_error: float
    command: np.ndarray

    def pulse(self):
        # Do not accelerate diagonally across the flight. Steer along its
        # incoming direction, with the same turn limit as a normal crossing.
        speed = .6 if abs(self.heading_error) <= .35 else min(.3, self.command[0])
        return np.array([speed, np.clip(2. * self.heading_error, -.35, .35)])


def stair_slope(delta):
    """Ignore level approaches whose endpoint lies only one tread higher/lower."""
    rise = np.abs(delta[..., 2])
    return (rise > LEVEL_TOLERANCE_M) & (rise > STAIR_GRADE * np.hypot(delta[..., 0], delta[..., 1]))


def stair_segment(waypoints, index, landing_crossing=False):
    """Return the active rising or falling segment, including its last stride."""
    if not 0 < index < len(waypoints):
        return None
    if landing_crossing and abs(waypoints[index][2] - waypoints[index-1][2]) <= LEVEL_TOLERANCE_M:
        index -= 1
    if index > 0 and stair_slope(np.subtract(waypoints[index], waypoints[index-1])):
        return index
    return None


def load_environment(path, scene, route, *, layers=None):
    spec = validate_environment(read(path))
    if spec["route_waypoints_sha256"] != route_digest(route["waypoints"]):
        raise ValueError("Environment belongs to another navigation route")
    layers = spec.get("scene_layers_sha256", layers)
    if (not layers or composition_digest(layers) != spec["scene_composition_sha256"]
            or str(Path(scene).resolve()) not in dict(layers)):
        raise ValueError("Environment belongs to different scene geometry")
    verify_files(dict(layers))
    return spec


class SupportedFootprints:
    """Measure distance to the exterior of the local supported footprint union.

    Adjacent treads and overlapping cells are joined before measuring distance.
    Cells on a different level or above/below the query are excluded.
    """

    def __init__(self, planes, polygons, max_step, heights=None):
        self.planes = np.asarray(planes)
        self.heights = np.asarray(heights) if heights is not None else None
        # Allow neighboring tread heights and small foot swing clearances.
        self.support_tolerance = max(.10, 2 * max_step)
        self.polygons = list(polygons)

    @classmethod
    def from_supports(cls, supports, max_step):
        planes, polygons = zip(*support_layers(supports))
        boundary = cls(planes, polygons, max_step)
        boundary.support_tolerance = max_step + EPS
        return boundary

    @lru_cache(maxsize=256)
    def region(self, indices):
        polygon = shapely.union_all([self.polygons[i] for i in indices], grid_size=EPS)
        return polygon, polygon.boundary

    def margins(self, positions, ground_z, *, support_only=False, tolerance=None):
        xyz = np.asarray(positions, dtype=float).reshape(-1, 3)
        ground = np.broadcast_to(ground_z, (len(xyz),))
        floors = xyz[:, :2] @ self.planes[:, :2].T + self.planes[:, 2]
        tolerance = self.support_tolerance if tolerance is None else tolerance
        eligible = abs(floors - ground[:, None]) <= tolerance + EPS
        if not support_only and self.heights is not None:
            eligible &= ((xyz[:, 2, None] >= floors - EPS)
                         & (xyz[:, 2, None] <= floors + self.heights + EPS))
        groups = defaultdict(list)
        for i, mask in enumerate(eligible):
            indices = tuple(np.flatnonzero(mask))
            if indices:
                groups[indices].append(i)
        # Use a finite negative value when no nearby supported surface was found.
        margins = np.full(len(xyz), -.5)
        points = shapely.points(xyz[:, :2])
        for indices, rows in groups.items():
            region, boundary = self.region(indices)
            locations = points[rows]
            inside = shapely.covers(region, locations)
            margins[rows] = np.where(inside, shapely.distance(boundary, locations),
                                    -shapely.distance(region, locations))
        return margins

    def clear_segments(self, starts, ends, margin):
        """Check a small edge clearance along straight supported ground segments."""
        if margin <= 0. or not len(starts):
            return np.ones(len(starts), dtype=bool)
        lengths = np.linalg.norm(ends - starts, axis=1)
        # Sample densely compared with the requested clearance, including endpoints.
        counts = np.maximum(2, np.ceil(lengths / max(.02, margin / 2)).astype(int) + 1)
        result = np.empty(len(starts), dtype=bool)
        for i in range(0, len(starts), 512):
            section = slice(i, i + 512)
            n = counts[section]
            positions = np.concatenate([np.linspace(a, b, count)
                                        for a, b, count in zip(starts[section], ends[section], n)])
            values = self.margins(positions, positions[:, 2], support_only=True)
            result[section] = np.minimum.reduceat(values, np.r_[0, n.cumsum()[:-1]]) >= margin - 2*EPS
        return result

    def lateral_shortfall(self, points, ground_z, normal, margin):
        """Measure unsupported lateral reach without expanding risers or cell seams."""
        probes = np.repeat(np.asarray(points, float)[:, None, :], 2, axis=1)
        normals = np.broadcast_to(normal, (len(points), 2))
        probes[:, :, :2] += normals[:, None, :] * np.array([-margin, margin])[None, :, None]
        ground = np.broadcast_to(ground_z, (len(points),))
        side = self.margins(probes.reshape(-1, 3), np.repeat(ground, 2), support_only=True)
        return np.clip(-side.reshape(-1, 2).min(axis=1), 0., margin)

    def lateral_penalty(self, starts, ends, *, stair_margin=0.):
        """Softly prefer more real support on both sides of a travel segment."""
        delta = ends - starts
        lengths = np.linalg.norm(delta[:, :2], axis=1)
        directions = np.divide(delta[:, :2], lengths[:, None],
                               out=np.zeros_like(delta[:, :2]), where=lengths[:, None]>1e-8)
        lateral = np.c_[-directions[:, 1], directions[:, 0]]
        offsets = np.array([-.35, -.25, -.15, .15, .25, .35])
        counts = np.maximum(1, np.ceil(lengths/.20).astype(int))
        result = np.empty(len(starts))
        for i in range(0, len(starts), 512):
            section = slice(i, i+512)
            n = counts[section]
            centers = np.concatenate([a + (b-a)*((np.arange(count)+.5)/count)[:, None]
                                      for a, b, count in zip(starts[section], ends[section], n)])
            side = np.repeat(lateral[section], n, axis=0)
            samples = np.repeat(centers[:, None, :], len(offsets), axis=1)
            samples[:, :, :2] += side[:, None, :] * offsets[None, :, None]
            points = samples.reshape(-1, 3)
            distances = self.margins(points, points[:, 2], support_only=True)
            missing = (distances < -2*EPS).reshape(-1, len(offsets)).mean(axis=1)
            if stair_margin > 0.:
                stairs = np.repeat(stair_slope(delta[section]), n)
                if stairs.any():
                    gap = self.lateral_shortfall(centers[stairs], centers[stairs, 2],
                                                 side[stairs], stair_margin)
                    missing[stairs] += (gap / stair_margin) ** 2
            result[section] = np.add.reduceat(missing, np.r_[0, n.cumsum()[:-1]])/n
        return result


class EnvironmentBoundary(SupportedFootprints):
    def __init__(self, spec):
        cells = validate_environment(spec)["cells"]
        self.ids = [c["id"] for c in cells]
        self.a = np.asarray([c["A"] for c in cells])
        self.b = np.asarray([c["b"] for c in cells])
        super().__init__([c["support_plane"] for c in cells],
                         [Polygon(np.asarray(c["vertices"])[:4, :2]) for c in cells],
                         spec["max_step_m"], [c["height_m"] for c in cells])

        self._treads = shapely.STRtree(self.polygons)
        self.max_step = spec["max_step_m"]

    def foot_reference(self, xyz, route_z):
        """Use a real, unambiguous tread for raised feet, never project onto a void.

        A swing foot can be several risers above its footprint. The flight
        height only identifies the local level. The supporting plane supplies
        the height, and the original XYZ remains the measured observation.
        """
        feet = np.asarray(xyz, dtype=float).reshape(-1, 3)
        ref = feet[:, 2].copy()
        route_z = np.broadcast_to(route_z, ref.shape)
        query = np.flatnonzero(ref > route_z + self.support_tolerance - self.max_step)
        if not len(query):
            return ref
        rows, cells = self._treads.query(shapely.points(feet[query, :2]), predicate="intersects")
        rows = query[rows]
        planes = self.planes[cells]
        z = np.einsum("ij,ij->i", feet[rows, :2], planes[:, :2]) + planes[:, 2]
        # A riser seam, overlaid platform or ramp is ambiguous. Coincident
        # cells on the same tread may legitimately overlap.
        local = ((z >= route_z[rows] - self.max_step - EPS)
                 & (z <= ref[rows] + self.max_step + EPS))
        lo, hi = np.full(len(feet), np.inf), np.full(len(feet), -np.inf)
        np.minimum.at(lo, rows[local], z[local])
        np.maximum.at(hi, rows[local], z[local])
        flat = np.ones(len(feet), dtype=bool)
        np.logical_and.at(flat, rows[local], np.linalg.norm(planes[local, :2], axis=1) <= EPS)
        use = (flat & np.isfinite(lo) & (hi - lo <= EPS)
               & (np.abs(lo - route_z) <= self.max_step + EPS)
               & (ref - lo > self.support_tolerance + EPS))
        ref[use] = lo[use]
        return ref

    def memberships(self, position):
        inside = (self.a @ np.asarray(position) <= self.b + EPS).all(axis=1)
        return [self.ids[i] for i in np.flatnonzero(inside)]


class EnvironmentController:
    """Apply a small soft edge margin to measured motion, using no root box."""

    def __init__(self, spec, route, horizon_s=.4, *, forward_speed=.5):
        self.boundary = EnvironmentBoundary(spec)
        self.route = np.asarray(route["waypoints"], dtype=float)
        self.margin = float(route.get("environment_margin_m", DEFAULT_MARGIN_M))
        # Previously sampled routes retain their recorded single-margin policy.
        self.stair_margin = float(route.get("stair_edge_margin_m", self.margin))
        self.horizon = float(horizon_s)
        self.crossing_speed = min(.5, forward_speed)
        self.aligned_speed = min(1., forward_speed)
        self.cleared_landing = -1
        self.short_approach = None
        self.turn_steps = 0
        self.turn_reference = None
        self.turn_recovery = False
        if not math.isfinite(self.margin) or not 0 <= self.margin <= .20:
            raise ValueError("Environment edge margin must be between 0 and 20 cm")
        if not self.margin <= self.stair_margin <= .20:
            raise ValueError("Stair edge margin must be at least the base margin and at most 20 cm")

    def ground_height(self, xy, index):
        a, b = self.route[max(0, index - 1)], self.route[min(index, len(self.route) - 1)]
        d = b[:2] - a[:2]
        norm = d @ d
        if norm < 1e-12:
            return np.full(np.asarray(xy).shape[:-1], b[2])
        fraction = np.clip((xy - a[:2]) @ d / norm, 0., 1.)
        return a[2] + fraction * (b[2] - a[2])

    def _predict(self, position, heading, velocity, yaw_rate, commands, index, horizon):
        dt = horizon / 6
        speed, turn = commands.T
        theta = np.full(len(commands), heading)
        omega = np.full(len(commands), yaw_rate)
        velocity = np.broadcast_to(velocity, (len(commands), 2)).copy()
        xy = np.broadcast_to(position[:2], (len(commands), 2)).copy()
        ground_start = self.ground_height(position[:2], index)
        paths, grounds = [], []
        for _ in range(6):
            omega += min(1., dt / .2) * (turn - omega)
            theta += dt * omega
            target = speed[:, None] * np.c_[np.cos(theta), np.sin(theta)]
            velocity += min(1., dt / .15) * (target - velocity)
            xy += dt * velocity
            ground = self.ground_height(xy, index)
            paths.append(np.c_[xy, position[2] + ground - ground_start])
            grounds.append(ground)
        return np.stack(paths, axis=1), np.stack(grounds, axis=1), theta

    def _foot_ground(self, points, index):
        if not 0 < index < len(self.route):
            return points[:, 2]
        if stair_segment(self.route, index) is None:
            # Simplification can put the first tread on a long, shallow
            # approach. Do not treat level landings or other corridors as stairs.
            dz = self.route[index, 2] - self.route[index-1, 2]
            if abs(dz) <= LEVEL_TOLERANCE_M:
                return points[:, 2]
            adjacent = [j for j in (index - 1, index + 1)
                        if stair_segment(self.route, j) is not None]
            # A connector between two flights can be a turning landing even
            # when the simplified segment includes one riser. Keep its guard.
            if len(adjacent) != 1:
                return points[:, 2]
            j, = adjacent
            if dz * (self.route[j, 2] - self.route[j-1, 2]) <= 0:
                return points[:, 2]
        return self.boundary.foot_reference(points, self.ground_height(points[:, :2], index))

    def _shortfall(self, points, ground, distances, normal):
        deficit = np.maximum(0., self.margin - distances)
        if normal is not None:
            near = distances < self.stair_margin
            if near.any():
                side = self.boundary.lateral_shortfall(points[near], ground[near], normal, self.stair_margin)
                deficit[near] = np.maximum(deficit[near], side)
        return deficit

    def _cost(self, position, heading, velocity, yaw_rate, commands, nominal, index, feet,
              horizon, foot_weight, normal=None):
        paths, grounds, theta = self._predict(position, heading, velocity, yaw_rate, commands, index, horizon)
        future = self.boundary.margins(paths.reshape(-1, 3), grounds.ravel()).reshape(grounds.shape)
        minimum = future.min(axis=1)
        turn_weight = .5 if self.turn_recovery else .25
        cost = 4. * (commands[:, 0] - nominal[0]) ** 2 + turn_weight * (commands[:, 1] - nominal[1]) ** 2
        root_risk = self._shortfall(paths.reshape(-1, 3), grounds.ravel(), future.ravel(), normal)
        cost += 80. * root_risk.reshape(grounds.shape).max(axis=1) ** 2
        cost += 400. * np.maximum(0., -minimum) ** 2
        if feet is not None:
            # Predict the measured foot layout approximately over the short
            # horizon. Swing-leg placement is governed by the learned policy.
            offset = feet[:, :2] - position[:2]
            angle = theta - heading
            x = np.cos(angle)[:, None] * offset[:, 0] - np.sin(angle)[:, None] * offset[:, 1]
            y = np.sin(angle)[:, None] * offset[:, 0] + np.cos(angle)[:, None] * offset[:, 1]
            feet_xy = paths[:, -1, None, :2] + np.stack((x, y), axis=-1)
            dz = paths[:, -1, 2] - position[2]
            foot_z = feet[None, :, 2] + dz[:, None]
            foot_points = np.concatenate((feet_xy, foot_z[:, :, None]), axis=2)
            probes = foot_points.reshape(-1, 3)
            reference = self._foot_ground(probes, index)
            foot_distances = self.boundary.margins(probes, reference, support_only=True)
            foot_risk = self._shortfall(probes, reference, foot_distances, normal)
            # The penalty stays soft for stepping and momentary swing.
            cost += foot_weight * foot_risk.reshape(len(commands), -1).max(axis=1) ** 2
        return cost, minimum, paths[:, -1]

    def passed_switchback(self, position, index, clearance, feet):
        """Do not backtrack to a bend already crossed on a supported landing."""
        if self.cleared_landing != index or index < 1 or index+2 >= len(self.route):
            return False
        a, b, c, d = self.route[index-1:index+3]
        if (not stair_slope(b-a) or b[2] <= a[2] or abs(c[2]-b[2]) > LEVEL_TOLERANCE_M
                or not stair_slope(d-c) or d[2] <= c[2]
                or (b[:2]-a[:2]) @ (d[:2]-c[:2]) >= 0):
            return False
        # Only an interior projection on the actual connecting segment.
        # Final goals and the entry of the next flight keep their normal checks.
        out = c[:2]-b[:2]
        length = np.linalg.norm(out)
        delta = np.asarray(position[:2])-b[:2]
        if length <= .12 or abs(position[2]-clearance-b[2]) >= .12:
            return False
        travel = delta @ out / length
        if not .12 < travel < length or np.linalg.norm(delta - travel*out/length) >= .12:
            return False
        if feet is None or len(feet) != 4 or np.min(np.asarray(feet)[:,2]) < b[2]-LEVEL_TOLERANCE_M:
            return False
        margins = self.boundary.margins(feet, b[2], support_only=True, tolerance=LEVEL_TOLERANCE_M)
        return bool(margins.min() >= self.margin)

    def landing_stride(self, position, heading, index, feet, command, *, aligning_goal=False):
        """Finish a rise along the incoming route before turning on a landing."""
        if (aligning_goal or not (command[0] or command[2]) or feet is None
                or len(feet) != 4 or not 0 < index < len(self.route)):
            return None
        position = np.asarray(position, dtype=float)
        # The root can pass the waypoint while the hind feet are on the tread.
        for i in (index, index - 1):
            if i <= max(0, self.cleared_landing) or i + 1 >= len(self.route):
                continue
            a, b, c = self.route[i-1:i+2]
            if b[2] - a[2] <= LEVEL_TOLERANCE_M or abs(c[2]-b[2]) > LEVEL_TOLERANCE_M:
                continue
            delta = position[:2] - b[:2]
            tangent = b[:2] - a[:2]
            length = np.linalg.norm(tangent)
            if length < 1e-6 or np.linalg.norm(delta) > .65:
                continue
            tangent = tangent / length
            along = delta @ tangent
            if along > .35:
                continue
            # Use the same near-level union as the planner. A raised swing foot
            # projects onto its support, irrespective of its current height.
            runout, rear = position.copy(), b.copy()
            runout[:2] += tangent * .35
            rear[:2] -= tangent * .25
            margins = self.boundary.margins(np.vstack((feet, runout, rear)), b[2], support_only=True,
                                            tolerance=LEVEL_TOLERANCE_M)
            if margins[:4].min() >= self.margin:
                self.cleared_landing = i
                continue
            if margins[4] < self.margin or margins[:4].max() < 0.:
                continue
            error = math.remainder(math.atan2(tangent[1], tangent[0]) - heading, 2*math.pi)
            if abs(error) > math.pi/3:
                continue
            # A waypoint sufficiently far onto the landing already allows
            # the hind feet to clear. Preserve its approach gait and speed.
            if i == index and margins[5] >= self.margin and command[0] > .03:
                speed, turn = min(command[0], self.crossing_speed), command[2]
            else:
                speed, turn = self.crossing_speed, 2.*error
            # Keep the gait through the last riser. A turn slowdown intended
            # for the platform must not strand the rear pair on the last tread.
            # Only accelerate an aligned ascent with measured front support,
            # room for the next full stride and a nonzero configured speed.
            if (b[2] - a[2] > .08 and stair_slope(b - a) and abs(error) <= .25
                    and margins[4] >= self.stair_margin and self.crossing_speed >= .4):
                speed = min(.56, 1.12 * self.crossing_speed)
                # On an uninterrupted straight climb the old .56 cap could stop
                # the gait before the hind feet left the final riser. Maintain
                # the requested cruise only if the exit offers room to brake.
                # The same forecast below still checks the body and all feet.
                exit_xy = c[:2] - b[:2]
                exit_run = float(exit_xy @ tangent)
                exit_offset = np.linalg.norm(exit_xy - exit_run * tangent)
                if (self.aligned_speed > speed and abs(error) <= .18
                        and exit_run >= .65 and exit_offset <= .20 * exit_run
                        and margins[4] >= self.stair_margin):
                    speed = self.aligned_speed
                turn = 2. * error
            return LandingStride(i, float(-along), error, np.array([speed, np.clip(turn, -.35, .35)]))
        return None

    def apply(self, position, heading, command, velocity, yaw_rate, index, feet=None, *,
              recovering=False, reverse_turn=False, aligning_goal=False, stride=_DETECT_STRIDE):
        position, velocity = np.asarray(position, float), np.asarray(velocity, float)
        feet = np.asarray(feet, float) if feet is not None else None
        nominal = np.array([command[0], command[2]])
        navigating = not aligning_goal and np.any(nominal)
        # Only the caller that timed a stall on this stride can request a pulse.
        # A generic turn-recovery attempt never authorizes landing acceleration.
        if not navigating:
            stride = None
        pulse = recovering and stride is not _DETECT_STRIDE and stride is not None
        if stride is _DETECT_STRIDE:
            stride = self.landing_stride(position, heading, index, feet, command)
        crossing = None if stride is None else (stride.pulse() if pulse else stride.command)
        if crossing is not None:
            nominal = crossing
        elif navigating and 1 < index < len(self.route):
            a, b, c = self.route[index-2:index+1]
            if (abs(b[2]-a[2]) <= LEVEL_TOLERANCE_M and c[2]-b[2] > .35
                    and np.linalg.norm(position[:2]-b[:2]) < .45):
                # Align to the next flight on level ground, before stepping up.
                error = math.remainder(math.atan2(c[1]-b[1], c[0]-b[0]) - heading, 2*math.pi)
                # After crossing the bend obliquely the next riser is
                # close. Finish aligning before accelerating into it.
                short = self.short_approach == index
                if abs(error) > (.10 if short else .18):
                    nominal = np.array([0., np.clip(2.*error, -.5, .5)])
                elif short and not recovering:
                    nominal[0] = min(nominal[0], .28)
        turning = (not aligning_goal and crossing is None and not recovering and abs(nominal[1]) > .20 and
                   (abs(nominal[0]) < .01 or self.turn_reference is not None or self.turn_recovery))
        if turning:
            if self.turn_reference is None:
                self.turn_reference = heading
            self.turn_steps += 1
            if self.turn_steps >= 25:
                progress = math.remainder(heading - self.turn_reference, 2 * math.pi)
                if progress * math.copysign(1., nominal[1]) < .06:
                    self.turn_recovery = True
                self.turn_reference = heading
                self.turn_steps = 0
            if self.turn_recovery:
                # Engage the walking gait when the policy cannot produce
                # sustained in-place rotation. The same edge check governs
                # this small moving turn on any supported surface.
                nominal[0] = .18
        else:
            self.turn_steps = 0
            self.turn_reference = None
            self.turn_recovery = False
        ground = self.ground_height(position[:2], index)
        actual_margin = self.boundary.margins(position[None], ground)[0]
        ids = self.boundary.memberships(position)
        foot_ground = self._foot_ground(feet, index) if feet is not None else None
        foot_distances = (self.boundary.margins(feet, foot_ground, support_only=True)
                          if feet is not None else None)
        retreat = (not aligning_goal and crossing is None and recovering and reverse_turn and feet is not None
                   and np.ptp(feet[:, 2]) <= .12 and actual_margin >= .20
                   and foot_distances.min() >= -.05)
        if retreat:
            # A blocked turn may have less room ahead of the feet than
            # behind them. Alternate a short reverse turn with forward
            # recovery on supported, approximately level ground.
            nominal[0] = -min(.22, abs(nominal[0]))
        previous = self.route[max(0, index-1)]
        target = self.route[min(index, len(self.route)-1)]
        horizontal = np.linalg.norm(target[:2]-previous[:2])
        grade = float((target[2]-previous[2])/horizontal) if horizontal > 1e-6 else 0.
        descending = grade < -STAIR_GRADE
        flight = stair_segment(self.route, index, crossing is not None)
        normal = None
        if flight is not None and self.stair_margin > self.margin:
            dx, dy = self.route[flight, :2] - self.route[flight-1, :2]
            normal = np.array([-dy, dx]) / max(math.hypot(dx, dy), 1.e-8)
        edge_margin = self.stair_margin if flight is not None else self.margin
        horizon = max(self.horizon, .6) if descending else self.horizon
        foot_weight = 20. if descending else 12.
        speed_limit = None
        if descending and nominal[0] > .01:
            risk = (float(self._shortfall(feet, foot_ground, foot_distances, normal).max())
                    if foot_distances is not None else 0.)
            # Leave more time for the next foothold on an actual descending
            # surface, especially when a measured foot approaches its edge.
            speed_limit = .26 - .04 * min(1., risk / (edge_margin + .04))
            if not recovering:
                nominal[0] = min(nominal[0], speed_limit)
            if not self.turn_recovery:
                nominal[1] = np.clip(nominal[1], -.4, .4)
        commands = nominal[None, :]
        cost, minimum, predicted = self._cost(position, heading, velocity, yaw_rate,
                                               commands, nominal, index, feet, horizon, foot_weight, normal)
        if cost[0] > 1e-8 and abs(nominal[0]) > .01:
            speeds = nominal[0] * np.array([1., .75, .5, .25, 0.])
            if descending and nominal[0] >= .18:
                speeds = np.unique(np.r_[np.maximum(speeds[:-1], .18), 0.])
            turn_limit = .35 if crossing is not None else (.4 if descending and not self.turn_recovery else .5)
            low = 0. if descending and nominal[1] > .20 else -turn_limit
            high = 0. if descending and nominal[1] < -.20 else turn_limit
            turns = np.unique(np.clip([nominal[1], nominal[1] - .25, nominal[1] + .25,
                                       low, 0., high], low, high))
            commands = np.array([(v, w) for v in speeds for w in turns])
            cost, minimum, predicted = self._cost(position, heading, velocity, yaw_rate,
                                                   commands, nominal, index, feet, horizon, foot_weight, normal)
        best = int(cost.argmin())
        speed, turn = commands[best]
        result = [float(speed), 0., float(turn)]
        info = {
            "status": "ok",
            "inside": bool(ids),
            "cell_id": ids[0] if ids else None,
            "containing_cell_ids": ids,
            "root_slack_m": float(actual_margin),
            "edge_margin_m": edge_margin,
            "terrain_grade": grade,
            "landing_crossing": crossing is not None,
            "landing_recovery": bool(pulse and speed > .03),
            "landing_remaining_m": None if stride is None else stride.remaining_m,
            "prediction_horizon_s": horizon,
            "turn_recovery_active": self.turn_recovery,
            "reverse_turn_recovery": bool(retreat and result[0] < 0.),
            "predicted_minimum_slack_m": float(minimum[best]),
            "predicted_root_xyz": predicted[best].tolist(),
            "nominal_command": list(command),
            "filtered": bool(np.linalg.norm(np.asarray(result) - command) > 1e-7),
        }
        if foot_distances is not None:
            info["foot_support_margins_m"] = foot_distances.tolist()
            info["foot_support_reference_z_m"] = foot_ground.tolist()
        if speed_limit is not None:
            info["stability_speed_limit_m_s"] = speed_limit
        return result, info
