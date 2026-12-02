"""Grounded explicit placement and per-part checks; no robot skill certification."""

import math
from itertools import combinations

from shapely.geometry import Point, Polygon

from ..scene.attachments import overlaps
from ..scene.layout import footprint
from ..scene.structure import room_door_areas


def world_part(item, part):
    angle = math.radians(item.yaw_deg)
    x, y, z = part.center_m
    center = (item.position_m[0] + x * math.cos(angle) - y * math.sin(angle),
              item.position_m[1] + x * math.sin(angle) + y * math.cos(angle))
    return {"object_name": item.id + "/" + part.name, "dimensions_m": part.dimensions_m,
            "center_xy_m": center, "base_z_m": item.position_m[2] + z - part.dimensions_m[2] / 2,
            "footprint_m": list(footprint(part.dimensions_m, center, item.yaw_deg).exterior.coords)}


def locate_object(item, scene, room, settings):
    request = item.placement
    if request.door_id is None:
        return item.model_copy(update={"position_m": (*request.position_xy_m, scene["elevation_m"]),
                                       "yaw_deg": request.yaw_deg})
    door = next((d for d in scene["doors"] if d["id"] == request.door_id and room["id"] in d["rooms"]), None)
    if door is None or door["connection_type"] != "door":
        raise ValueError("threshold anchor must be a real door adjacent to its room")
    if item.dimensions_m[0] > door["width_m"] - .12 or item.dimensions_m[2] >= door["height_m"]:
        raise ValueError("threshold does not fit the door opening and frame clearance")
    wall = next(w for w in scene["walls"] if w["id"] == door["wall_id"])
    a, b = wall["segment"]
    dx, dy = (b[0] - a[0]) / wall["length_m"], (b[1] - a[1]) / wall["length_m"]
    normal = (-dy, dx)
    polygon = Polygon(room["vertices"], room.get("holes", []))
    x, y = door["center_xy_m"]
    if not polygon.contains(Point(x + normal[0] * .01, y + normal[1] * .01)):
        normal = (-normal[0], -normal[1])
    offset = scene["wall_thickness"] / 2 + settings.wall_clearance_m + item.dimensions_m[1] / 2
    return item.model_copy(update={"position_m": (x + normal[0] * offset, y + normal[1] * offset, scene["elevation_m"]),
                                   "yaw_deg": math.degrees(math.atan2(dy, dx))})


def place_objects(objects, scenes, settings):
    floors = {scene["floor_index"]: scene for scene in scenes}
    placed, errors, all_parts = [], [], []
    for item in objects:
        scene = floors.get(item.placement.floor)
        room = next((r for r in scene["rooms"] if r["id"] == item.placement.room_id), None) if scene else None
        if room is None or room.get("type", "").lower() in {"stair", "elevator"}:
            errors.append(f"{item.id}:missing_floor_room_or_unsupported_vertical_core")
            continue
        try:
            item = locate_object(item, scene, room, settings)
        except ValueError as exc:
            errors.append(f"{item.id}:{exc}")
            continue
        safe = Polygon(room["vertices"], room.get("holes", [])).buffer(
            -scene["wall_thickness"] / 2 - settings.wall_clearance_m, join_style=2)
        portals = room_door_areas(scene, room["id"])
        for part in item.parts:
            geometry = world_part(item, part)
            polygon = Polygon(geometry["footprint_m"])
            if not safe.buffer(1e-7).covers(polygon):
                errors.append(f"{item.id}/{part.name}:out_of_room_or_intersects_wall")
            if (geometry["base_z_m"] < scene["elevation_m"] - 1e-7 or
                    geometry["base_z_m"] + part.dimensions_m[2] > scene["elevation_m"] + scene["wall_height"]):
                errors.append(f"{item.id}/{part.name}:invalid_height")
            for portal in portals:
                if portal["id"] != item.placement.door_id and polygon.intersection(Polygon(portal["polygon"])).area > 1e-7:
                    errors.append(f"{item.id}/{part.name}:door_reserve:{portal['id']}")
            all_parts.append((item.placement.floor, item.id, geometry))
        placed.append(item)
    for (floor_a, id_a, a), (floor_b, id_b, b) in combinations(all_parts, 2):
        if floor_a == floor_b and id_a != id_b and overlaps(a, b):
            errors.append(f"overlap:{a['object_name']}:{b['object_name']}")
    return placed, {"passed": not errors, "errors": errors, "object_count": len(objects), "part_count": len(all_parts),
                    "robot_traversal_verified": False,
                    "scope": "grounded_parts_room_bounds_wall_clearance_door_reserves_and_3d_box_overlap"}
