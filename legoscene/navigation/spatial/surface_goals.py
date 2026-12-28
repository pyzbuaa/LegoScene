"""Sample XYZ observation poses for LegoScene's existing semantic goals."""
import math

import numpy as np
from scipy.spatial import cKDTree
from shapely import Polygon, covers, points as xy_points

from .support_sampling import opposing_face_offsets
from ..vlntube import get_opposing_faces_info


class SightLines:
    def __init__(self, objects):
        self.objects = objects
        self.low = np.array([item["low"] for item in objects])
        self.high = np.array([item["high"] for item in objects])
        self.face_bounds = [(item["triangles"].min(1), item["triangles"].max(1)) for item in objects]

    def reaches(self, origin, target, prim):
        lower, upper = np.minimum(origin, target), np.maximum(origin, target)
        overlaps = ((self.low <= upper) & (self.high >= lower)).all(axis=1)
        delta = target - origin
        for index in np.flatnonzero(overlaps):
            item = self.objects[index]
            if item["path"] == prim or item["path"].startswith(prim + "/"):
                continue
            low, high = self.face_bounds[index]
            candidates = item["triangles"][((low <= upper) & (high >= lower)).all(axis=1)]
            a, b = candidates[:, 1] - candidates[:, 0], candidates[:, 2] - candidates[:, 0]
            h = np.cross(delta, b)
            determinant = np.einsum("ij,ij->i", a, h)
            inverse = np.divide(1., determinant, out=np.zeros_like(determinant), where=abs(determinant) > 1e-9)
            shift = origin - candidates[:, 0]
            u = np.einsum("ij,ij->i", shift, h) * inverse
            cross = np.cross(shift, a)
            v = cross @ delta * inverse
            distance = np.einsum("ij,ij->i", b, cross) * inverse
            if np.any((u >= 0) & (v >= 0) & (u + v <= 1) & (distance > 1e-6) & (distance < 1)):
                return False
        return True


def goal_viewpoint(target, room, positions, node_ids, clearance, spacing, config, rng, visible):
    """Apply the original opposing-face observation rule to supported XYZ positions."""
    polygon = Polygon(room["vertices"], room.get("holes", []))
    node_ids = node_ids[covers(polygon, xy_points(positions[node_ids, :2]))]
    if not len(node_ids):
        return None

    poses = positions[node_ids]
    neighbors = cKDTree(poses[:, :2])
    low = np.asarray(target["bbox_min_m"])
    high = np.asarray(target["bbox_max_m"])
    target_center = (low + high) / 2
    choices = []
    for face in get_opposing_faces_info(low, high):
        center, normal = face["center"][:2], face["normal"][:2]
        visited = set()
        for offset in opposing_face_offsets(normal, config, rng):
            distance, local_index = neighbors.query(center + offset)
            if distance > spacing / math.sqrt(2) + 1e-7 or local_index in visited:
                continue
            visited.add(local_index)
            position = poses[local_index]
            yaw = math.atan2(center[1] - position[1], center[0] - position[0])
            if not visible(target, position, yaw, target_center):
                continue

            delta = poses[:, :2] - center
            ranges = np.linalg.norm(delta, axis=1)
            fan = ((ranges > 0) & (ranges <= config.max_goal_distance_m)
                   & (delta @ normal >= ranges * math.cos(math.radians(30))))
            risk = np.sum(1 / (clearance[node_ids[fan]] ** 2 + 1e-6)) if fan.any() else math.inf
            choices.append((risk, {
                "node": int(node_ids[local_index]), "position_m": position.tolist(),
                "yaw_rad": yaw, "face_center_xyz_m": list(face["center"]),
                "static_line_of_sight": True,
            }))
            break
    return min(choices, key=lambda choice: choice[0])[1] if choices else None
