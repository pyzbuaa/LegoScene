"""Shortest paths on the existing four-neighbor, equal-length motion graph."""

from collections import deque

import numpy as np


def validate_graph(occupancy, edges):
    if occupancy.ndim != 2 or not occupancy.size or not np.isin(occupancy, [0, 1]).all():
        raise ValueError("Occupancy must be a nonempty two-dimensional 0/1 array")
    if edges.shape != occupancy.shape + (2,) or edges.dtype != np.bool_:
        raise ValueError("Edges must be bool[rows, columns, 2]")
    if edges[:, -1, 0].any() or edges[-1, :, 1].any():
        raise ValueError("Edges cannot leave the map boundary")
    if (np.any(edges[:, :-1, 0] & ~(occupancy[:, :-1].astype(bool) & occupancy[:, 1:].astype(bool)))
            or np.any(edges[:-1, :, 1] & ~(occupancy[:-1, :].astype(bool) & occupancy[1:, :].astype(bool)))):
        raise ValueError("Edges cannot connect blocked centers")


def neighbors(edges, row, column):
    rows, columns = edges.shape[:2]
    if column + 1 < columns and edges[row, column, 0]:
        yield row, column + 1
    if row + 1 < rows and edges[row, column, 1]:
        yield row + 1, column
    if column > 0 and edges[row, column - 1, 0]:
        yield row, column - 1
    if row > 0 and edges[row - 1, column, 1]:
        yield row - 1, column


def compute_goal_distances(occupancy, edges, goal_cells):
    """Return step distances and next cells toward the nearest supplied goal."""
    validate_graph(occupancy, edges)
    distances = np.full(occupancy.shape, -1, dtype=np.int32)
    next_cells = np.full(occupancy.shape + (2,), -1, dtype=np.int32)
    goals = sorted(set(tuple(cell) for cell in goal_cells))
    if not goals:
        raise ValueError("At least one goal cell is required")
    rows, columns = occupancy.shape
    for row, column in goals:
        if not (0 <= row < rows and 0 <= column < columns) or not occupancy[row, column]:
            raise ValueError("Goal cells must be free centers inside the map")
        distances[row, column] = 0
    queue = deque(goals)
    while queue:
        row, column = queue.popleft()
        for y, x in neighbors(edges, row, column):
            if distances[y, x] < 0:
                distances[y, x] = distances[row, column] + 1
                next_cells[y, x] = row, column
                queue.append((y, x))
    return distances, next_cells


def restore_path(start_cell, distances, next_cells):
    row, column = map(int, start_cell)
    rows, columns = distances.shape
    if not (0 <= row < rows and 0 <= column < columns) or distances[row, column] < 0:
        raise ValueError("Start cell cannot reach any goal")
    path = [(row, column)]
    for _ in range(int(distances[row, column])):
        y, x = map(int, next_cells[row, column])
        if (not (0 <= y < rows and 0 <= x < columns) or abs(y - row) + abs(x - column) != 1
                or distances[y, x] != distances[row, column] - 1):
            raise ValueError("Invalid shortest-path next-cell chain")
        row, column = y, x
        path.append((row, column))
    return path


def sample_starts(distances, resolution_m, config, rng):
    length = distances * resolution_m
    eligible = np.argwhere((distances > 0) & (length >= config.min_path_m - 1e-8)
                           & (length <= config.max_path_m + 1e-8))
    selected = []
    for index in rng.permutation(len(eligible)):
        cell = eligible[index]
        if selected and np.any(np.linalg.norm(np.asarray(selected) - cell, axis=1)
                               * resolution_m < config.start_separation_m - 1e-8):
            continue
        selected.append(tuple(map(int, cell)))
        if len(selected) == config.episodes_per_target:
            break
    return selected
