"""Refine switchbacks with tread centerlines and a supported turn across the landing."""
import numpy as np


def flight_axis(start, end, supports):
    delta = end - start
    length = np.linalg.norm(delta[:2])
    direction = delta[:2] / length
    transverse = np.array([-direction[1], direction[0]])
    centers = np.array([(low + high) / 2 for low, high in supports.horizontal_patches]).reshape(-1, 3)
    along = (centers[:, :2] - start[:2]) @ direction / length
    lateral = (centers[:, :2] - start[:2]) @ transverse
    heights = centers[:, 2]
    on_flight = ((along > .15) & (along < .85) & (abs(lateral) < .85)
                 & (abs(heights - start[2] - along * delta[2]) < .13))
    tread_z = np.round(heights[on_flight], 5)
    unique = np.unique(tread_z)
    if len(unique) < 4:
        return None
    treads = centers[on_flight, :2]
    centers_xy = np.array([treads[tread_z == z].mean(axis=0) for z in unique])
    midpoint = centers_xy.mean(axis=0)
    _, _, axes = np.linalg.svd(centers_xy - midpoint, full_matrices=False)
    axis = axes[0]
    if abs(axis @ direction) < .95:
        return None
    profile = ((along > -.1) & (along < 1.1)
               & (abs((centers[:, :2] - midpoint) @ np.array([-axis[1], axis[0]])) < .24)
               & (abs(heights - start[2] - along * delta[2]) < .16))
    steps = centers[profile][np.argsort(along[profile])]
    return (midpoint, axis), steps


def align(point, line):
    origin, axis = line
    xy = origin + ((point[:2] - origin) @ axis) * axis
    return np.r_[xy, point[2]]


def _with_approach(points, runup_m):
    """Stage the turn on level ground. All segments still need a full support and body check."""
    room, tread, far = points[:-2], points[-2], points[-1]
    outward = tread[:2] - far[:2]
    outward /= np.linalg.norm(outward)
    lateral = np.array([-outward[1], outward[0]])
    entry = tread.copy()
    entry[:2] += runup_m * outward
    entry[2] = points[0, 2]
    offset = (room[-1, :2] - entry[:2]) @ lateral
    if entry[2] > tread[2]:
        if len(room) >= 2 and np.linalg.norm(room[-1, :2] - entry[:2]) < .85:
            # Project a nearby turn onto the exit axis. Leave the rest of the room route alone.
            if abs(offset) < .15:
                entry[:2] += ((room[-1, :2] - entry[:2]) @ outward) * outward
            room = room[:-1]
        elif len(room) == 1 and abs(offset) < 1.:
            entry[:2] += .35 * offset * lateral
    elif abs(offset) > .4:
        # Split long diagonals so the turn at the stair mouth is on the floor.
        corner = entry.copy()
        corner[:2] += np.sign(offset) * (.82 if abs(offset) < 1. else .68) * lateral
        if len(room) > 1 and np.linalg.norm(room[-1, :2] - corner[:2]) < .45:
            room = room[:-1]
        room = np.vstack((room, corner))
    return np.vstack((room, entry, tread, far))


def center_switchback(waypoints, supports, max_step, runup_m=None, *, preserve_endpoints=False):
    """Use actual tread surfaces and an intervening shared horizontal platform."""
    deltas = np.diff(waypoints, axis=0)
    climbs = np.flatnonzero(abs(deltas[:, 2]) >= .35)
    if len(climbs) != 2:
        return None
    first, second = climbs
    tangent = deltas[climbs, :2]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    if tangent[0] @ tangent[1] > -.7 or deltas[first, 2] * deltas[second, 2] <= 0:
        return None
    flights = [flight_axis(waypoints[i], waypoints[i + 1], supports) for i in climbs]
    if any(flight is None for flight in flights):
        return None
    axes, profiles = zip(*flights)
    # The room approaches may turn through doorways far from either stair axis.
    # Refine only the two flights. Keep the sampled route on both floors intact.
    before = np.array(waypoints[:first + 2], dtype=float, copy=True)
    after = np.array(waypoints[second:], dtype=float, copy=True)
    before[-2:] = [align(point, axes[0]) for point in before[-2:]]
    after[:2] = [align(point, axes[1]) for point in after[:2]]
    if runup_m is not None and not preserve_endpoints:
        direction = axes[0][1].copy()
        if direction @ (waypoints[first + 1, :2] - waypoints[first, :2]) < 0.:
            direction *= -1.
        before[0, :2] = profiles[0][0, :2] - runup_m * direction
    # Fit the inclined volume to actual tread centers. Using arbitrary grid
    # samples across a flight changes the plane's intercept at its landings.
    if len(before) >= 3 and len(after) >= 3:
        before[-2] = align(profiles[0][0], axes[0])
        before[-1] = align(profiles[0][-1], axes[0])
        after[0] = align(profiles[1][0], axes[1])
        after[1] = align(profiles[1][-1], axes[1])
    if preserve_endpoints:
        before[0] = waypoints[0]
        after[-1] = waypoints[-1]
    if (np.linalg.norm(before[0, :2] - waypoints[0, :2]) > .65
            or np.linalg.norm(after[-1, :2] - waypoints[-1, :2]) > .65):
        return None
    if preserve_endpoints and runup_m is not None and len(before) >= 3 and len(after) >= 3:
        before = _with_approach(before, runup_m)
        after = _with_approach(after[::-1], runup_m)[::-1]
    turn = (waypoints[first + 1] + waypoints[second]) / 2
    candidates = []
    for low, high in supports.horizontal_patches:
        center = (low + high) / 2
        if abs(center[2] - turn[2]) > .09 or np.linalg.norm(center[:2] - turn[:2]) > 1.5:
            continue
        portals = np.array([align(center, axis) for axis in axes])
        if np.all(portals[:, :2] >= low[:2] + .1) and np.all(portals[:, :2] <= high[:2] - .1):
            candidates.append((np.prod(high[:2] - low[:2]), portals))
    if not candidates:
        return None
    _, portals = max(candidates, key=lambda item: item[0])
    centered = np.concatenate((before, portals, after))
    flight_starts = {len(before) - 2: 0, len(before) + len(portals): 1}
    refined = [centered[0]]
    for i, (start, end) in enumerate(zip(centered, centered[1:])):
        flight = flight_starts.get(i)
        if flight is not None and not supports.supports_segment(start, end, max_step):
            steps = profiles[flight]
            if len(steps) >= 3:
                refined.extend(align(point, axes[flight]) for point in (steps[0], steps[len(steps) // 2], steps[-1]))
        refined.append(end)
    refined = np.array(refined)
    moving = np.linalg.norm(np.diff(refined[:, :2], axis=0), axis=1) > .04
    keep = np.r_[True, moving]
    if preserve_endpoints and not keep[-1]:
        keep[-2], keep[-1] = False, True
    return refined[keep]
