"""Measured geometry helpers for the local placement and USD adapters."""

import math

import numpy as np
from shapely.affinity import rotate, translate
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

def footprint(dimensions, center, yaw):
    width, depth = dimensions[:2]
    if yaw % 90 == 0:
        if yaw % 180:
            width, depth = depth, width
        return box(center[0] - width / 2, center[1] - depth / 2,
                   center[0] + width / 2, center[1] + depth / 2)
    return translate(
        rotate(box(-width / 2, -depth / 2, width / 2, depth / 2), yaw, origin=(0, 0)), *center
    )


def front_vector(axis, yaw):
    if axis is None:
        return None
    x, y = {"+X": (1, 0), "-X": (-1, 0), "+Y": (0, 1), "-Y": (0, -1)}[axis]
    angle = math.radians(yaw)
    return np.array(
        (x * math.cos(angle) - y * math.sin(angle), x * math.sin(angle) + y * math.cos(angle))
    )


def navigable(room, placements, portals, *, radius, wall_margin, require_objects=True):
    doors = [Polygon(p["polygon"]) for p in portals]
    doors = [p for p in doors if room.buffer(.1).covers(p.centroid) or p.intersection(room).area > .005]
    if not doors:
        return True  # MANSION skips reachability when no usable door is supplied.
    safe = room.buffer(-wall_margin, join_style="mitre") if wall_margin else room
    obstacles = [Polygon(item["footprint_m"]) for item in placements]
    obstacles += [Polygon(part["footprint_m"]) for item in placements for part in item.get("privacy_geometry", [])]
    if obstacles:
        safe = safe.difference(unary_union(obstacles))
    safe = safe.buffer(-radius + .001)
    if safe.is_empty:
        return False
    components = list(safe.geoms) if safe.geom_type == "MultiPolygon" else [safe]
    component = next((part for part in components if part.intersects(doors[0].buffer(radius + .05))), None)
    if component is None:
        component = next((part for part in components if part.intersects(doors[0].centroid.buffer(radius + .1))), None)
    if component is None:
        component = next((part for part in sorted(components, key=lambda p: p.area, reverse=True)
                          if part.intersects(room.exterior.buffer(radius + .05))), None)
    if component is None:
        component = max(components, key=lambda p: p.area)
    if require_objects:
        for item in placements:
            polygon = Polygon(item["footprint_m"])
            if not component.intersects(polygon.buffer(.25)):
                return False
    for door in doors[1:]:
        if not component.intersects(door.buffer(.25)) and not component.intersects(door.centroid.buffer(radius + .05)):
            return False
    return True
