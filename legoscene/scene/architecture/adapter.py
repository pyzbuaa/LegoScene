"""Convert the saved MANSION structure to the existing furniture/USD schema.

Door apertures are generated from explicit procedural dimensions. Window
assets without dimensions remain planning records.
"""

import copy

from shapely.geometry import LineString, Polygon

from .door_geometry import generate_door_geometry


def to_local_scene(scene, floorplan, index, geometry, placement=None):
    scene = copy.deepcopy(scene)
    generate_door_geometry(scene, geometry, placement)
    rooms = []
    nodes = {node["id"]: node for node in floorplan.get("nodes", [])}
    for source in scene["rooms"]:
        room = copy.deepcopy(source)
        node = nodes[room["id"]]
        room.update(type=node.get("type", ""), floor_material=room["floor_design"],
                    wall_material=room["wall_design"],
                    area=Polygon(room["vertices"]).area)
        rooms.append(room)
    walls = {}
    wall_ids = {}
    for source in scene["walls"]:
        if source["id"].endswith("|exterior"):
            continue
        segment = source["segment"]
        key = tuple(sorted(tuple(point) for point in segment))
        if key not in walls:
            walls[key] = {"id": f"wall_{len(walls)}", "segment": copy.deepcopy(segment),
                          "rooms": [], "length_m": source["width"], "openings": []}
        if source["roomId"] not in walls[key]["rooms"]:
            walls[key]["rooms"].append(source["roomId"])
        wall_ids[source["id"]] = walls[key]
    # Open walls are real wall removals and require no door/window asset.
    doors = []
    open_walls = []
    for index_open, segment in enumerate(scene.get("open_walls", {}).get("segments", [])):
        line = LineString(segment)
        owners = [r["id"] for r in rooms
                  if Polygon(r["vertices"]).boundary.intersection(line).length > 1e-6]
        wall = {"id": f"open_wall_{index_open}", "segment": copy.deepcopy(segment),
                "rooms": owners, "length_m": line.length, "openings": []}
        door = {"id": f"open_{index_open}", "wall_id": wall["id"], "rooms": owners,
                "connection_type": "open", "width_m": line.length,
                "center_m": line.length / 2, "center_xy_m": list(line.centroid.coords[0]),
                "height_m": scene["wall_height"], "kind": "doors"}
        wall["openings"].append(door)
        walls[("open", index_open)] = wall
        doors.append(door)
        open_walls.append(wall["id"])
    height = scene["wall_height"]
    clear_height = height - geometry.floor_thickness_m - geometry.ceiling_thickness_m
    for door in doors:
        door["height_m"] = clear_height
    for source in scene["doors"]:
        parameters = source.get("procedural_geometry")
        if parameters is None:
            continue
        wall = wall_ids.get(source["wall0"]) or wall_ids[source["wall1"]]
        line = LineString(wall["segment"])
        center = LineString(source["doorSegment"]).centroid
        door = {**parameters, "id": f"door_{len(doors)}", "source_id": source["id"],
                "wall_id": wall["id"], "rooms": [r for r in (source["room0"], source["room1"]) if r != "exterior"],
                "center_m": line.project(center), "openable": False, "kind": "doors"}
        # Native per-room wall faces can cover different collinear extents.
        # Cut both profiles; bare apertures generate no frame geometry.
        for source_id in dict.fromkeys((source["wall0"], source["wall1"])):
            other = wall_ids.get(source_id)
            if other is None or any(hole["id"] == door["id"] for hole in other["openings"]):
                continue
            other["openings"].append({**door, "wall_id": other["id"],
                "center_m": LineString(other["segment"]).project(center),
                "render_frame": parameters["frame_generated"] and other is wall})
        doors.append(door)
    return {
        "boundary": copy.deepcopy(floorplan["boundary"]), "rooms": rooms,
        "walls": list(walls.values()), "wall_height": clear_height,
        "wall_thickness": geometry.wall_thickness_m,
        "main_room": next((r["id"] for r in rooms if r["type"].lower() == "main"),
                          rooms[0]["id"] if rooms else None),
        "required_connections": [list(pair) for pair in scene.get("room_pairs", [])],
        "doors": doors, "windows": [], "open_walls": open_walls,
        "door_plans": copy.deepcopy(scene["doors"]),
        "window_plans": copy.deepcopy(scene["windows"]),
        "architecture_assets_pending": ["materials", "windows"],
        "floor_index": index, "elevation_m": (index - 1) * height, "floor_height_m": height,
        "floor_objects": [], "wall_objects": [], "small_objects": [],
    }
