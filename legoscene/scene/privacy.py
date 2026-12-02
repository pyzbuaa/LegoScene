"""Architectural stalls around real ArtVIP toilets; never substitute a fake suite."""

import math

import numpy as np
from shapely.geometry import Point, Polygon


def privacy_stall(pose, room, wall_margin):
    from .layout import footprint, front_vector

    front = front_vector(pose.get("front_axis"), pose["yaw_deg"])
    if front is None:
        raise ValueError("Toilet privacy stalls require an evidenced functional front")
    right = np.array((front[1], -front[0]))
    center = np.array(pose["center_xy_m"])
    corners = np.array(pose["footprint_m"]) - center
    half_depth = max(abs(corners @ front))
    half_width = max(abs(corners @ right))
    back = -half_depth
    if room.boundary.distance(Point(center + front * back)) > wall_margin + 0.04:
        return None
    width = max(1.05, half_width * 2 + 0.35)
    end = half_depth + 0.8
    depth = end - back
    yaw = math.degrees(math.atan2(right[1], right[0]))
    parts = []

    def part(name, x, y, w, d, height, rotation=yaw):
        point = center + right * x + front * y
        polygon = footprint((w, d, height), point, rotation)
        parts.append(
            {
                "name": name,
                "center_xy_m": list(map(float, point)),
                "dimensions_m": [w, d, height],
                "base_z_m": 0.0,
                "yaw_deg": rotation,
                "footprint_m": list(map(list, polygon.exterior.coords)),
            }
        )

    for sign, label in ((-1, "left"), (1, "right")):
        part(label, sign * (width / 2 + 0.015), (back + end) / 2, 0.03, depth, 2.0)
        side = (width - 0.8) / 2
        part("front_" + label, sign * (0.4 + side / 2), end, side, 0.03, 2.0)
    part("open_door", -0.4, end + 0.38, 0.76, 0.03, 1.9, yaw + 90)
    reserve = Polygon(
        [
            center + right * x + front * y
            for x, y in (
                (-width / 2 - 0.03, back),
                (width / 2 + 0.03, back),
                (width / 2 + 0.03, end + 0.8),
                (-width / 2 - 0.03, end + 0.8),
            )
        ]
    )
    if not room.buffer(-wall_margin, join_style="mitre").buffer(1e-8).covers(reserve):
        return None
    return {
        "layout_envelope_m": list(map(list, reserve.exterior.coords)),
        "privacy_geometry": parts,
    }
