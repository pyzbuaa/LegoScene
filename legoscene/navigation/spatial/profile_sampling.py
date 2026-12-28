"""Choose endpoints on the existing XYZ support graph, without changing it."""
from collections import defaultdict
from functools import cached_property

import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra


LEVEL_EPS = .015
APPROACH_M = (.45, 1.60)


def stair_context(path):
    """Measure actual floor travel before and after a staircase, including detours."""
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    z = path[:, 2]
    if abs(z[-1] - z[0]) <= LEVEL_EPS:
        raise ValueError("No elevation change in stair action")
    first = np.flatnonzero(abs(z-z[0]) > LEVEL_EPS)[0]
    last = np.flatnonzero(abs(z-z[-1]) > LEVEL_EPS)[-1]
    entry, exit_ = float(lengths[:first-1].sum()), float(lengths[last+1:].sum())
    # A heading-aware route may shift one or two cells to take a safer approach.
    if min(entry, exit_) < .25 or max(entry, exit_) > APPROACH_M[1] + .4:
        raise ValueError("Stair action lacks a short supported approach or exit")
    if np.any(np.sign(z[-1]-z[0]) * np.diff(z) < -LEVEL_EPS):
        raise ValueError("Stair action reverses vertical direction")
    return {"approach_m": entry, "exit_m": exit_}


def check_landing_exit(path):
    """Choose a usable stop on the upper landing, relative to this route's heading."""
    path = np.asarray(path, dtype=float)
    if path[-1, 2] < path[0, 2]:
        path = path[::-1]
    top = int(np.flatnonzero(path[:, 2] < path[-1, 2] - LEVEL_EPS)[-1]) + 1
    run = path[top, :2] - path[top-1, :2]
    norm = np.linalg.norm(run)
    if norm < 1e-6:
        raise ValueError("Invalid approach to upper landing")
    heading = run / norm
    clear = path[-1, :2] - path[top, :2]
    forward = float(clear @ heading)
    lateral = abs(float(clear[0]*heading[1] - clear[1]*heading[0]))
    # Avoid a turn or a stop while rear feet are still on the top step.
    # Does not constrain lateral position on the flight.
    if forward < .65 or lateral > .55 * forward:
        raise ValueError("Insufficient straight landing space after final tread")
    # The foot of a flight also needs a short approach in the direction of travel.
    first = int(np.flatnonzero(path[:, 2] > path[0, 2] + LEVEL_EPS)[0])
    if first + 1 < len(path) and path[first+1, 2] > path[first, 2] + LEVEL_EPS:
        axis = path[first+1, :2] - path[first, :2]
        axis = axis / max(1e-9, np.linalg.norm(axis))
        delta = path[first, :2] - path[0, :2]
        along = float(delta @ axis)
        if along < .65 or abs(float(delta[0]*axis[1] - delta[1]*axis[0])) > .55 * along:
            raise ValueError("Insufficient aligned space at lower landing")


class ProfileEndpoints:
    """Sparse, batch-local endpoint queries. Only the original planner creates paths."""

    def __init__(self, levels, floors, points, graph, room, rng):
        self.levels, self.floors, self.points = levels, floors, points
        self.graph, self.room, self.rng = graph, room, rng
        self.local = {}

    def _metric(self, graph, points):
        metric = graph.astype(float, copy=True)
        origins = np.repeat(np.arange(len(points)), np.diff(metric.indptr))
        metric.data = np.linalg.norm(points[origins] - points[metric.indices], axis=1)
        return metric

    def _floor_metric(self, floor):
        if floor not in self.local:
            ids = self.floors[floor]
            self.local[floor] = self._metric(self.graph[ids][:, ids], self.points[ids])
        return self.local[floor]

    @cached_property
    def metric(self):
        return self._metric(self.graph, self.points)

    @cached_property
    def components(self):
        return connected_components(self.graph, directed=False)[1]

    def _landing(self, floor, links):
        """Follow the floor graph away from the tread, never through a wall or void."""
        ids = self.floors[floor]
        rows, adjacent = np.asarray(links, dtype=int).T
        portals = np.unique(rows)
        distance, _, source = dijkstra(self._floor_metric(floor), indices=portals,
                                       min_only=True, return_predecessors=True, limit=APPROACH_M[1])
        candidates = np.flatnonzero(np.isfinite(distance) & (distance >= .25))
        if not len(candidates):
            return np.empty(0, dtype=int)
        # Prefer a straight approach with space for all feet, while allowing a
        # short or offset landing. No lateral constraint is added to the route.
        normal = np.zeros((len(ids), 2))
        np.add.at(normal, rows, self.points[ids[rows], :2] - self.points[adjacent, :2])
        anchors = source[candidates]
        delta = self.points[ids[candidates], :2] - self.points[ids[anchors], :2]
        direction = normal[anchors]
        aligned = (delta * direction).sum(axis=1) >= (
            .80 * distance[candidates] * np.linalg.norm(direction, axis=1))
        pool = ids[candidates]
        preferred = (distance[candidates] >= APPROACH_M[0]) & (self.room[pool] >= .30)
        for mask in (aligned & preferred, preferred, aligned):
            if mask.any():
                return pool[mask]
        return pool

    @cached_property
    def staircases(self):
        # Remove only declared endpoint floors for this component query. Intermediate
        # treads and switchback landings stay connected. Independent staircases
        # between the same two levels therefore keep separate pairs of entrances.
        remaining = np.ones(len(self.points), dtype=bool)
        for ids in self.floors.values():
            remaining[ids] = False
        inside = np.flatnonzero(remaining)
        if len(self.levels) < 2 or not len(inside):
            return []
        labels = connected_components(self.graph[inside][:, inside], directed=False)[1]
        contacts = defaultdict(lambda: defaultdict(list))
        for floor, ids in self.floors.items():
            links = self.graph[ids][:, inside].tocoo()
            for row, col in zip(links.row, links.col):
                contacts[labels[col]][floor].append((row, inside[col]))
        pairs = []
        for group in contacts.values():
            ordered = sorted(group, key=self.levels.get)
            for low, high in zip(ordered, ordered[1:]):
                a, b = self._landing(low, group[low]), self._landing(high, group[high])
                if len(a) and len(b):
                    pairs.append((low, high, a, b))
        return pairs

    def stairs(self, kind, limit):
        seen = set()
        if not self.staircases:
            return
        for _ in range(8 * limit):
            low, high, a, b = self.staircases[self.rng.randint(len(self.staircases))]
            start, goal = int(self.rng.choice(a)), int(self.rng.choice(b))
            if (start, goal) in seen:
                continue
            seen.add((start, goal))
            if kind == "downstairs":
                low, high, start, goal = high, low, goal, start
            yield dict(start=start, goal=goal, start_floor=low, goal_floor=high)
            if len(seen) >= limit:
                return

    def connected(self, kind, limit, minimum, maximum):
        """Draw by reachable distance, even when XY endpoints are close across floors."""
        choices = []
        for floor, starts in self.floors.items():
            if not len(starts):
                continue
            for dest, goals in self.floors.items():
                dz = self.levels[dest] - self.levels[floor]
                direction = "flat" if not dz else "upstairs" if dz > 0 else "downstairs"
                if not len(goals) or direction != kind or abs(dz) > maximum:
                    continue
                if floor == dest:
                    if len(starts) > 1:
                        choices.append((floor, dest, None))
                else:
                    linked = starts[np.isin(self.components[starts], self.components[goals])]
                    if len(linked):
                        choices.append((floor, dest, linked))
        if not choices:
            return
        seen = set()
        # One bounded distance vector per start, never an all-pairs distance matrix.
        for _ in range(limit * 2):
            floor, dest, linked = choices[self.rng.randint(len(choices))]
            starts = self.floors[floor] if linked is None else linked
            goals = self.floors[dest]
            local = self.rng.randint(len(starts))
            start = int(starts[local])
            if floor == dest:
                dist = dijkstra(self._floor_metric(floor), indices=local, limit=maximum)
            else:
                dist = dijkstra(self.metric, indices=start, limit=maximum)[goals]
            pool = goals[(dist >= minimum - 1.e-8) & np.isfinite(dist) & (goals != start)]
            if not len(pool):
                continue
            # Try one alternative before changing starts on a constrained graph.
            for goal in self.rng.choice(pool, min(2, len(pool)), replace=False):
                goal = int(goal)
                if (start, goal) in seen:
                    continue
                seen.add((start, goal))
                yield dict(start=start, goal=goal, start_floor=floor, goal_floor=dest)
                if len(seen) >= limit:
                    return
