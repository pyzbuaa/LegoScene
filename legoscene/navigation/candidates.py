"""VLNTube representative starts and opposing-face endpoints on local grids."""

import math
import random

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.distance import cdist
from shapely import covers, points
from shapely.geometry import Polygon

from .vlntube import get_opposing_faces_info


def medoids(samples, count=5):
    """KMedoids defaults: Euclidean distance, heuristic initialization, alternate updates."""
    distances = cdist(samples, samples)
    indices = np.argpartition(distances.sum(axis=1), count - 1)[:count]
    for _ in range(300):
        previous = indices.copy()
        labels = distances[indices].argmin(axis=0)
        for cluster in range(count):
            members = np.flatnonzero(labels == cluster)
            if not len(members):
                continue
            costs = distances[np.ix_(members, members)].sum(axis=1)
            best = costs.argmin()
            if costs[best] < distances[indices[cluster], members].sum():
                indices[cluster] = members[best]
        if np.array_equal(indices, previous):
            break
    return np.unique(samples[indices], axis=0)


def representative_starts(navigation):
    """Stage 1: 2,000 uniform room samples, up to five unique KMedoids representatives."""
    cells = np.argwhere(navigation["occupancy"])
    metadata = navigation["metadata"]
    xy = np.asarray(metadata["origin_xy_m"]) + (cells[:, ::-1] + .5) * metadata["resolution_m"]
    locations = points(xy)
    rng = random.Random(1024)
    starts = []
    for room in navigation["scene"]["rooms"]:
        if room.get("type", "").lower() in {"stair", "elevator"}:
            continue
        eligible = cells[covers(Polygon(room["vertices"], room.get("holes", [])), locations)]
        if not len(eligible):
            continue
        samples = np.asarray([rng.choice(eligible) for _ in range(2000)])
        # Source KMedoids/unique ordering is (x, y); local array indices are (row, col).
        starts.extend(tuple(map(int, cell[::-1])) for cell in medoids(samples[:, ::-1]))
    return starts


def opposing_face_viewpoint(target, room, navigation, config, rng):
    """Sample each largest opposing face's 60-degree arc; choose the safer room-local face."""
    occupancy = navigation["occupancy"]
    metadata = navigation["metadata"]
    origin, resolution = np.asarray(metadata["origin_xy_m"]), metadata["resolution_m"]
    polygon = Polygon(room["vertices"], room.get("holes", []))
    clearance = distance_transform_edt(np.pad(occupancy, 1))[1:-1, 1:-1]
    grid = np.indices(occupancy.shape).transpose(1, 2, 0)[..., ::-1]
    xy = origin + (grid + .5) * resolution
    choices = []
    for face in get_opposing_faces_info(target["bbox_min_m"], target["bbox_max_m"]):
        center, normal = face["center"][:2], face["normal"][:2]
        for _ in range(1000):
            radius = math.sqrt(config.min_goal_distance_m ** 2 + rng.random() * (
                config.max_goal_distance_m ** 2 - config.min_goal_distance_m ** 2))
            theta = 2 * math.pi * rng.random()
            offset = radius * np.array([math.cos(theta), math.sin(theta)])
            if np.dot(offset / radius, normal) < math.cos(math.radians(30)):
                continue
            col, row = np.floor((center + offset - origin) / resolution).astype(int)
            if not (0 <= row < occupancy.shape[0] and 0 <= col < occupancy.shape[1] and occupancy[row, col]):
                continue
            point = origin + (np.array([col, row]) + .5) * resolution
            # Source samples once per face, then checks whether that endpoint is in the target room.
            if covers(polygon, points(point)):
                delta = xy - center
                length = np.linalg.norm(delta, axis=2)
                fan = ((length <= config.max_goal_distance_m) & (length > 0)
                       & (np.sum(delta * normal, axis=2) >= length * math.cos(math.radians(30))))
                risk = float(np.sum(1 / (clearance[fan] ** 2 + 1e-6))) if fan.any() else math.inf
                choices.append((risk, {"cell": [int(row), int(col)],
                    "position_m": [*map(float, point), metadata["elevation_m"]],
                    "yaw_rad": math.atan2(center[1] - point[1], center[0] - point[0]),
                    "visibility_verified": False}))
            break
    return [min(choices, key=lambda item: item[0])[1]] if choices else []
