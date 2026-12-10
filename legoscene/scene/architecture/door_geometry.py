"""Deterministic bare apertures for native connection plans."""

import math
import json
from pathlib import Path

from shapely.geometry import LineString

from ..common import save_json


def generate_door_geometry(scene, settings, placement=None):
    """Realize fixed-size doors; with placement settings, open traversable short walls."""
    from ..vertical import realize_stair_doors
    realize_stair_doors(scene)
    if placement is not None:
        from .open_connections import open_short_connections
        open_short_connections(scene, settings, placement)
    walls = {wall["id"]: wall for wall in scene.get("walls", [])}
    room_ids = {room["id"] for room in scene.get("rooms", [])}
    occupied = []
    for door in scene.get("doors", []):
        if door.get("assetId") is not None or door.get("connection_type") == "open":
            continue
        label = str(door.get("id"))
        owners = [door.get("room0"), door.get("room1")]
        if any(owner not in room_ids and owner != "exterior" for owner in owners):
            raise ValueError(f"Door {label}: unknown connected room")
        # Recovery plans without an asset specification become a single opening.
        kind = door.get("connection_type") or "doorframe"
        size = door.get("size") or "single"
        if kind not in {"doorway", "doorframe"} or size not in {"single", "double"}:
            raise ValueError(f"Door {label}: unsupported connection type/size {kind}/{size}")
        points = door.get("connectionSegment")
        if not isinstance(points, (list, tuple)) or len(points) != 2:
            raise ValueError(f"Door {label}: missing connectionSegment")
        coords = [(p["x"], p["z"]) if isinstance(p, dict) else tuple(p) for p in points]
        if any(len(p) != 2 or not all(math.isfinite(v) for v in p) for p in coords):
            raise ValueError(f"Door {label}: invalid connectionSegment")
        line = LineString(coords)
        width = settings.door_single_width_m if size == "single" else settings.door_double_width_m
        clear_height = scene["wall_height"] - settings.floor_thickness_m - settings.ceiling_thickness_m
        # Keep the existing end clearance from perpendicular walls.
        margin = max(settings.wall_thickness_m / 2, settings.door_frame_thickness_m)
        if line.length < width + 2 * margin - 1e-7:
            raise ValueError(f"Door {label}: {size} opening needs {width + 2 * margin:.3f} m "
                             f"including end clearance; connection has {line.length:.3f} m")
        if settings.door_height_m > clear_height + 1e-7:
            raise ValueError(f"Door {label}: height {settings.door_height_m:.3f} m exceeds "
                             f"clear wall height {clear_height:.3f} m")
        source_walls = []
        for key in ("wall0", "wall1"):
            wall = walls.get(door.get(key))
            if wall is None or not LineString(wall["segment"]).buffer(1e-7).covers(line):
                raise ValueError(f"Door {label}: connectionSegment is not on {key}")
            source_walls.append(wall)
        start = line.interpolate((line.length - width) / 2)
        end = line.interpolate((line.length + width) / 2)
        segment = LineString([start, end])
        if any(segment.intersection(other).length > 1e-7 for other in occupied):
            raise ValueError(f"Door {label}: overlaps another opening")
        occupied.append(segment)
        center = segment.centroid
        reference = LineString(source_walls[0]["segment"])
        offsets = sorted(reference.project(p) for p in (start, end))
        a, b = start.coords[0], end.coords[0]
        normal = (-(b[1] - a[1]) / width, (b[0] - a[0]) / width)
        # Match the native selector's two one-metre approach strips, one per side.
        boxes = [[[a[0] + sign * normal[0], a[1] + sign * normal[1]],
                  [b[0] + sign * normal[0], b[1] + sign * normal[1]], list(b), list(a)]
                 for sign in (1, -1)]
        door.update(
            openable=False, openness=0,
            # Native placement expects the opening center in wall-local coordinates.
            assetPosition={"x": sum(offsets) / 2, "y": settings.door_height_m / 2, "z": 0.},
            doorSegment=[list(start.coords[0]), list(end.coords[0])],
            doorBoxes=boxes,
            holePolygon=[{"x": offsets[0], "y": 0., "z": 0.},
                         {"x": offsets[1], "y": settings.door_height_m, "z": 0.}],
            procedural_geometry={
                "connection_type": kind, "size": size,
                "width_m": width, "height_m": settings.door_height_m,
                "center_xy_m": list(center.coords[0]),
                "frame_thickness_m": 0.,
                "clear_width_m": width,
                "clear_height_m": settings.door_height_m,
                "leaf_generated": False, "frame_generated": False,
            },
        )
    return scene


def load_scene_with_doors(path, settings, stair_access=None, placement=None):
    """Upgrade saved native scenes without repeating connection planning."""
    path = Path(path)
    scene = json.loads(path.read_text())
    before = json.dumps(scene, sort_keys=True)
    if stair_access is not None:
        scene["stair_access"] = stair_access
    generate_door_geometry(scene, settings, placement)
    if json.dumps(scene, sort_keys=True) != before:
        save_json(path, scene)
    return scene
