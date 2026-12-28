"""A* search on the collision-checked graph of supported XYZ positions."""

import heapq
import math

import numpy as np

from ..action_planner import wrap_angle


def plan_shortest_on_support(positions, graph, start, goal, config, max_distance_m=math.inf):
    """Metric A* on the collision-checked XYZ support graph.

    Only the CSR topology is used. Each edge costs its 3-D length, so straight
    distance to the goal is a consistent lower bound. A heading change has
    no cost and a single distance label per node suffices.
    """
    points = np.asarray(positions, dtype=float)
    count = len(points)
    if points.shape != (count, 3) or graph.shape != (count, count) or graph.format != "csr":
        raise ValueError("Expected XYZ positions and their CSR support graph")
    if not (0 <= start < count and 0 <= goal < count) or not np.isfinite(points).all():
        raise ValueError("Invalid support coordinates or endpoints")
    if math.isnan(max_distance_m) or max_distance_m < 0:
        raise ValueError("Distance limit must be non-negative")
    if start == goal:
        return {"status": "same_endpoint"}

    # Access scalar coordinates directly, without allocating a NumPy vector
    # or computing lengths for the entire map for each sampled pair.
    x, y, z = (memoryview(axis) for axis in points.T)
    indices, offsets = memoryview(graph.indices), memoryview(graph.indptr)
    start, goal = int(start), int(goal)
    gx, gy, gz = x[goal], y[goal], z[goal]
    lower_bound = math.hypot(gx - x[start], gy - y[start], gz - z[start])
    if lower_bound > max_distance_m + 1e-8:
        return {"status": "no_path", "expansions": 0}
    best = [math.inf] * count
    best[start] = 0.
    parents = [-1] * count
    pending = [(lower_bound, lower_bound, start, 0.)]
    expansions = 0
    while pending:
        _, _, node, distance = heapq.heappop(pending)
        if distance != best[node]:
            continue
        if expansions >= config.max_expansions:
            return {"status": "expansion_limit", "expansions": expansions}
        expansions += 1
        if node == goal:
            path = [node]
            while path[-1] != start:
                path.append(parents[path[-1]])
            return {"status": "success", "nodes": path[::-1], "distance_m": distance,
                    "cost_m": distance, "expansions": expansions}
        px, py, pz = x[node], y[node], z[node]
        for offset in range(offsets[node], offsets[node + 1]):
            other = indices[offset]
            nx, ny, nz = x[other], y[other], z[other]
            candidate = distance + math.hypot(nx - px, ny - py, nz - pz)
            if candidate >= best[other]:
                continue
            remaining = math.hypot(gx - nx, gy - ny, gz - nz)
            if candidate + remaining > max_distance_m + 1e-8:
                continue
            best[other] = candidate
            parents[other] = node
            heapq.heappush(pending, (candidate + remaining, remaining, other, candidate))
    return {"status": "no_path", "expansions": expansions}


def plan_on_support(positions, graph, start, goal, config, max_distance_m=math.inf, *, turn_factors=None):
    """A* over supported XYZ nodes with turn cost and a metric distance bound."""
    if start == goal:
        return {"status": "same_endpoint"}

    from scipy.sparse.csgraph import dijkstra

    # The weighted reverse search omits turn cost, so it is a lower bound for A*.
    estimate, toward_goal = dijkstra(graph, indices=goal, return_predecessors=True)
    if not np.isfinite(estimate[start]):
        return {"status": "no_path", "expansions": 0}

    turn_step = math.radians(config.turn_angle_deg)
    remaining_distance = np.linalg.norm(positions - positions[goal], axis=1)
    cost_limit = math.inf
    if math.isfinite(max_distance_m):
        incumbent = [start]
        while incumbent[-1] != goal:
            incumbent.append(int(toward_goal[incumbent[-1]]))
        motions = np.diff(positions[incumbent], axis=0)
        headings = np.arctan2(motions[:, 1], motions[:, 0])
        turns = sum(abs(wrap_angle(change)) * (1. if turn_factors is None else turn_factors[node])
                    for node, change in zip(incumbent[1:-1], np.diff(headings)))
        incumbent_cost = estimate[start] + config.turn_cost_m * turns / turn_step
        if incumbent_cost <= max_distance_m:
            # Every route that improves this feasible one also fits the metric
            # bound, because the search cost is at least the travelled length.
            cost_limit = incumbent_cost
            max_distance_m = math.inf
        else:
            metric_graph = graph.copy()
            origins = np.repeat(np.arange(len(positions)), np.diff(graph.indptr))
            metric_graph.data = np.linalg.norm(positions[origins] - positions[graph.indices], axis=1)
            remaining_distance = dijkstra(metric_graph, indices=goal)
            if remaining_distance[start] > max_distance_m + 1e-8:
                return {"status": "no_path", "expansions": 0}
    # Keep immutable parents, as in plan_actions. Labels at the same incoming
    # edge can trade a shorter metric route for a lower search cost.
    states = [(start, -1, 0., 0., -1)]
    labels = {(start, -1): [0]}
    pending = [(estimate[start], estimate[start], 0)]
    expansions = 0
    while pending and expansions < config.max_expansions:
        _, _, index = heapq.heappop(pending)
        node, previous, distance, cost, parent = states[index]
        if index not in labels[(node, previous)]:
            continue
        expansions += 1
        if node == goal:
            path = [node]
            while parent >= 0:
                node, _, _, _, parent = states[parent]
                path.append(node)
            return {"status": "success", "nodes": path[::-1], "distance_m": distance,
                    "cost_m": cost, "expansions": expansions}

        heading = None
        if previous >= 0:
            delta = positions[node] - positions[previous]
            heading = math.atan2(delta[1], delta[0])
        for offset in range(graph.indptr[node], graph.indptr[node + 1]):
            other = int(graph.indices[offset])
            if other == previous:
                continue
            delta = positions[other] - positions[node]
            next_distance = distance + math.sqrt(delta @ delta)
            if next_distance + remaining_distance[other] > max_distance_m + 1e-8:
                continue
            turn_cost = 0.
            if heading is not None:
                next_heading = math.atan2(delta[1], delta[0])
                turn_cost = config.turn_cost_m * abs(wrap_angle(next_heading - heading)) / turn_step
                if turn_factors is not None:
                    turn_cost *= turn_factors[node]
            next_cost = cost + graph.data[offset] + turn_cost
            if next_cost + estimate[other] > cost_limit + 1e-8:
                continue
            key = (other, node)
            existing = labels.setdefault(key, [])
            if max_distance_m == math.inf:
                if existing and states[existing[0]][3] <= next_cost + 1e-9:
                    continue
                existing.clear()
            else:
                if any(states[i][2] <= next_distance + 1e-9 and states[i][3] <= next_cost + 1e-9
                       for i in existing):
                    continue
                existing[:] = [i for i in existing
                               if states[i][2] < next_distance - 1e-9 or states[i][3] < next_cost - 1e-9]
            next_index = len(states)
            existing.append(next_index)
            states.append((other, node, next_distance, next_cost, index))
            heapq.heappush(pending, (next_cost + estimate[other], estimate[other], next_index))
    return {"status": "expansion_limit" if pending else "no_path", "expansions": expansions}
