# Partition conversion and plotting from MANSION (Apache-2.0).
# Stair sizing and fitting use explicit procedural geometry requirements.
"""Fit computed stair-only cores before room subdivision."""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, box, LineString
from shapely.ops import unary_union


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_main_polygon(layout: Dict[str, Any]) -> List[List[float]]:
    nodes = layout.get("nodes", {})
    main = nodes.get("main", {})
    poly = main.get("polygon", [])
    return poly


def area_of(poly_coords: List[List[float]]) -> float:
    return float(Polygon(poly_coords).area) if poly_coords else 0.0


def validate_cores(program, main_poly, llm=None, max_rounds=2, enable_snap=True, geometry=None):
    """Place stair-only cores using computed dimensions and deterministic grid fitting."""
    from ..assets.config import GeometryConfig
    from ..scene.vertical import stair_dimensions
    settings = geometry or GeometryConfig()
    height = float(program.get("floor_height_m", 2.7))
    requirements = stair_dimensions(height, settings)
    requested = [c for c in program.get("vertical_connectivity", {}).get("cores", [])
                 if c.get("type", "").lower() == "stair"]
    if not requested and len(program.get("floors", [])) > 1:
        requested = [{"type": "stair", "x": [main_poly.centroid.x]*2, "y": [main_poly.centroid.y]*2}]
    result, occupied = [], []
    minx, miny, maxx, maxy = main_poly.bounds
    width, length = requirements["core_width_m"], requirements["core_length_m"]
    for core in requested:
        if any(not isinstance(core.get(axis), (list, tuple)) or len(core[axis]) != 2 for axis in ("x", "y")):
            raise ValueError("Stair location hint must contain two x and two y coordinates")
        xs, ys = [float(v) for v in core["x"]], [float(v) for v in core["y"]]
        if not all(math.isfinite(v) for v in xs+ys):
            raise ValueError("Stair location hint must be finite")
        cx, cy = sum(xs)/2, sum(ys)/2
        candidates = []
        for w, h in ((width, length), (length, width)):
            for x in range(math.ceil(minx), math.floor(maxx-w)+1):
                for y in range(math.ceil(miny), math.floor(maxy-h)+1):
                    rect = box(x, y, x+w, y+h)
                    if not main_poly.buffer(1e-9).covers(rect) or any(rect.intersection(p).area > 1e-7 for p in occupied):
                        continue
                    leftover = main_poly.difference(unary_union(occupied+[rect]))
                    if leftover.is_empty or leftover.geom_type != "Polygon":
                        continue
                    ends = [LineString([(x,y),(x+w,y)]), LineString([(x,y+h),(x+w,y+h)])] if w <= h else [
                        LineString([(x,y),(x,y+h)]), LineString([(x+w,y),(x+w,y+h)])]
                    minimum = settings.door_double_width_m+2*max(settings.wall_thickness_m/2,settings.door_frame_thickness_m)
                    if not any(edge.intersection(leftover.boundary).length >= minimum-1e-7
                               and edge.intersection(main_poly.boundary).length < edge.length-1e-7 for edge in ends):
                        continue
                    touching = rect.boundary.intersection(main_poly.boundary).length
                    candidates.append(((-touching if enable_snap else 0, (rect.centroid.x-cx)**2+(rect.centroid.y-cy)**2, x, y), rect))
        if not candidates:
            raise ValueError(f"No space for computed stair core {width}x{length} m with landing access")
        _, rect = min(candidates, key=lambda c: c[0])
        x0,y0,x1,y1 = rect.bounds
        occupied.append(rect)
        result.append({"type":"stair", "x":[x0,x1], "y":[y0,y1]})
    program["vertical_connectivity"] = {**program.get("vertical_connectivity", {}),
        "method": "stair" if result else "none", "cores": result, "stair_requirements": requirements,
        "justification": "Stair-only procedural cores sized from floor height, flights, platforms and wall clearance"}
    return result


def _remove_collinear(coords: List[List[float]]) -> List[List[float]]:
    """Remove collinear intermediate vertices from a polygon coordinate list."""
    if len(coords) < 3:
        return coords
    out: List[List[float]] = []
    n = len(coords)
    for i in range(n):
        px, py = coords[(i - 1) % n]
        cx, cy = coords[i]
        nx, ny = coords[(i + 1) % n]
        if (px == cx == nx) or (py == cy == ny):
            continue
        out.append(coords[i])
    return out


def to_layout_nodes(main_poly: Polygon, cores: List[Dict[str, Any]]) -> Dict[str, Any]:
    nodes: Dict[str, Any] = {}
    # Subtract stair cores from main while retaining the original exterior.
    core_polys = []
    for c in cores:
        try:
            x0, x1 = float(c["x"][0]), float(c["x"][1])
            y0, y1 = float(c["y"][0]), float(c["y"][1])
            core_polys.append(box(x0, y0, x1, y1))
        except Exception:
            continue

    if core_polys:
        try:
            main_poly = main_poly.difference(unary_union(core_polys))
        except Exception:
            pass

    main_coords: List[List[float]] = []
    holes: List[List[List[float]]] = []
    if not main_poly.is_empty:
        if main_poly.geom_type == 'Polygon':
            main_coords = [[float(x), float(y)] for x, y in list(main_poly.exterior.coords)[:-1]]
            holes = [[[float(x), float(y)] for x, y in list(ring.coords)[:-1]] for ring in main_poly.interiors]
        else:
            parts = list(main_poly.geoms)
            parts.sort(key=lambda g: g.area, reverse=True)
            if parts:
                main_coords = [[float(x), float(y)] for x, y in list(parts[0].exterior.coords)[:-1]]
                holes = [[[float(x), float(y)] for x, y in list(ring.coords)[:-1]] for ring in parts[0].interiors]
    main_coords = _remove_collinear(main_coords)
    holes = [_remove_collinear(h) for h in holes]

    # keep polygon as exterior list for backwards compatibility, attach holes separately
    nodes["main"] = {
        "polygon": main_coords,
        "holes": holes,
        "area": float(main_poly.area),
    }
    idx = {"stair": 0}
    for c in cores:
        t = c.get("type")
        x0, x1 = float(c["x"][0]), float(c["x"][1])
        y0, y1 = float(c["y"][0]), float(c["y"][1])
        poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        name = t
        if t in idx:
            idx[t] += 1
            name = f"{t}{'' if idx[t]==1 else '_'+str(idx[t])}"
        nodes[name] = {"polygon": poly, "area": float((x1 - x0) * (y1 - y0))}
    # total_area is based on the main area, avoiding double counting with the core
    total_area = area_of(main_coords)
    return {"nodes": nodes, "total_area": total_area}


def visualize_layout(layout: Dict[str, Any], out_path: str) -> None:
    nodes = layout.get("nodes", {})
    fig, ax = plt.subplots(figsize=(7, 6))

    # draw nodes
    colors = {
        "main": ("#B8D4E8", "blue"),
        "stair": ("#D3D3D3", "#666"),
    }
    all_pts: List[Tuple[float, float]] = []
    legend_handles = []
    from matplotlib.patches import Patch as LegendPatch
    for name, node in nodes.items():
        coords = node.get("polygon") or []
        holes = node.get("holes") or []
        if isinstance(coords, dict):
            coords = coords.get("exterior") or []
            holes = coords.get("holes") or holes if isinstance(coords, dict) else holes
        if len(coords) < 3:
            continue
        face, edge = colors.get(name.split('_')[0], ("#EEE", "#777"))
        poly = plt.Polygon(coords, closed=True, facecolor=face, edgecolor=edge, alpha=0.7, linewidth=1.8)
        ax.add_patch(poly)
        for h in holes:
            if not isinstance(h, list) or len(h) < 3:
                continue
            hole_poly = plt.Polygon(h, closed=True, facecolor='#ffffff', edgecolor=edge, alpha=1.0, linewidth=1.0)
            ax.add_patch(hole_poly)
        all_pts.extend(coords)
        cx = sum(p[0] for p in coords) / len(coords)
        cy = sum(p[1] for p in coords) / len(coords)
        ax.text(cx, cy, name, ha='center', va='center', fontsize=9)
        base = name.split('_')[0]
        if base not in [h.get_label() for h in legend_handles]:
            legend_handles.append(LegendPatch(facecolor=face, edgecolor=edge, label=base))

    # no entrance rendering

    if all_pts:
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        margin = 1
        x_min, x_max = math.floor(min(xs) - margin), math.ceil(max(xs) + margin)
        y_min, y_max = math.floor(min(ys) - margin), math.ceil(max(ys) + margin)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks(range(x_min, x_max + 1))
        ax.set_yticks(range(y_min, y_max + 1))
        ax.grid(True, linewidth=0.6, alpha=0.3)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Orthogonal Room Layout')
    if legend_handles:
        ax.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def run(
    program_path: str,
    layout_path: str,
    out_dir: str,
    llm: Optional[Any] = None,
    enable_snap: bool = True,
    single_output: bool = False,
    geometry=None,
) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    program = load_json(program_path)
    layout = load_json(layout_path)
    main_coords = get_main_polygon(layout)
    main_poly = Polygon(main_coords)

    cores = validate_cores(program, main_poly, llm=llm, enable_snap=enable_snap, geometry=geometry)
    with open(program_path, "w", encoding="utf-8") as f:
        json.dump(program, f, ensure_ascii=False, indent=2)

    # Build floor layouts.
    # Keep a copy of the original outline as 'boundary' so downstream can use
    # the true exterior without subtracting cores.
    boundary_obj = {"polygon": main_coords}
    floor1 = to_layout_nodes(main_poly, cores)
    floor1["boundary"] = boundary_obj
    others = to_layout_nodes(main_poly, cores)
    others["boundary"] = boundary_obj

    if single_output:
        floor_json = os.path.join(out_dir, "floor_polygon.json")
        floor_png = os.path.join(out_dir, "floor_polygon.png")
        with open(floor_json, "w", encoding="utf-8") as f:
            json.dump(floor1, f, ensure_ascii=False, indent=2)
        visualize_layout(floor1, floor_png)
        return {"floor_polygon_json": floor_json, "floor_polygon_png": floor_png}

    # Write JSONs (legacy split)
    floor1_json = os.path.join(out_dir, "floor1_polygon.json")
    others_json = os.path.join(out_dir, "other_floors_polygon.json")
    with open(floor1_json, "w", encoding="utf-8") as f:
        json.dump(floor1, f, ensure_ascii=False, indent=2)
    with open(others_json, "w", encoding="utf-8") as f:
        json.dump(others, f, ensure_ascii=False, indent=2)

    # Visualize
    floor1_png = os.path.join(out_dir, "floor1_polygon.png")
    others_png = os.path.join(out_dir, "other_floors_polygon.png")
    visualize_layout(floor1, floor1_png)
    visualize_layout(others, others_png)

    return {"floor1_json": floor1_json, "others_json": others_json, "floor1_png": floor1_png, "others_png": others_png}
