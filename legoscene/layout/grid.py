"""Adapted from MANSION (Apache-2.0); simulator-independent geometry helpers."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from shapely.geometry import Polygon, Point

EMPTY_ROOM_ID = -1


def polygon_to_grid(polygon_coords: List[List[float]], grid_size: float = 1.0) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Rasterize a polygon into a grid representation.

    Returns:
        grid: Grid array where -1 is outside and 0 is free interior.
        offset: Grid offset `(min_x, min_y)`.
    """
    poly = Polygon(polygon_coords)
    minx, miny, maxx, maxy = poly.bounds

    # Rasterize
    min_i = int(np.floor(minx / grid_size))
    min_j = int(np.floor(miny / grid_size))
    max_i = int(np.ceil(maxx / grid_size))
    max_j = int(np.ceil(maxy / grid_size))

    width = max_i - min_i
    height = max_j - min_j

    # Create raster
    grid = np.full((height, width), EMPTY_ROOM_ID, dtype=int)

    # fill inside
    for j in range(height):
        for i in range(width):
            x = (min_i + i + 0.5) * grid_size
            y = (min_j + j + 0.5) * grid_size
            p = Point(x, y)
            if poly.contains(p) or poly.touches(p):
                grid[j, i] = 0  # internal free

    return grid, (min_i, min_j)


def grid_to_polygons(grid: np.ndarray, grid_size: float, offset: Tuple[int, int]) -> Dict[int, List[List[float]]]:
    """
    Convert room-labeled grid cells back to polygons.

    Returns:
        Dict mapping `room_id -> polygon_coords`.
    """
    from shapely.ops import unary_union
    from shapely.geometry import box

    min_i, min_j = offset
    polygons = {}

    unique_ids = np.unique(grid)
    for room_id in unique_ids:
        if room_id == EMPTY_ROOM_ID or room_id == 0:
            continue

        # Find all cells belonging to this room
        cells = []
        coords = np.argwhere(grid == room_id)
        for j, i in coords:
            x0 = (min_i + i) * grid_size
            y0 = (min_j + j) * grid_size
            cells.append(box(x0, y0, x0 + grid_size, y0 + grid_size))

        if cells:
            # Merge all grids
            union_poly = unary_union(cells)
            if not union_poly.is_empty:
                def _largest_polygon(geom):
                    if geom.geom_type == "Polygon":
                        return geom
                    if geom.geom_type == "MultiPolygon":
                        return max(geom.geoms, key=lambda g: g.area)
                    return None

                poly = _largest_polygon(union_poly)
                if poly is not None and not poly.is_empty:
                    coords = list(poly.exterior.coords[:-1])
                    polygons[room_id] = [[float(x), float(y)] for x, y in coords]

    return polygons
