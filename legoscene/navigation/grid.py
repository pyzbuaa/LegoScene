"""Sample collision queries and preserve checked four-neighbor motion edges."""

from collections import deque
from pathlib import Path
import math

import numpy as np

from ..scene.common import save_json


def connected_components(occupancy, edges):
    """Positive labels for free centers; zero for blocked centers.

    edges[row, col, 0/1] connect that center to +X/+Y respectively.
    """
    rows, columns = occupancy.shape
    labels = np.zeros((rows, columns), dtype=np.int32)
    component = 0
    for row, column in np.argwhere(occupancy):
        if labels[row, column]:
            continue
        component += 1
        labels[row, column] = component
        queue = deque([(row, column)])
        while queue:
            y, x = queue.popleft()
            neighbors = []
            if x + 1 < columns and edges[y, x, 0]:
                neighbors.append((y, x + 1))
            if y + 1 < rows and edges[y, x, 1]:
                neighbors.append((y + 1, x))
            if x > 0 and edges[y, x - 1, 0]:
                neighbors.append((y, x - 1))
            if y > 0 and edges[y - 1, x, 1]:
                neighbors.append((y - 1, x))
            for next_y, next_x in neighbors:
                if occupancy[next_y, next_x] and not labels[next_y, next_x]:
                    labels[next_y, next_x] = component
                    queue.append((next_y, next_x))
    return labels


def build_navigation_map(queries, config, *, progress=None):
    resolution = config.navigation.resolution_m
    xmin, ymin, xmax, ymax = queries.support.bounds
    columns = math.ceil((xmax - xmin) / resolution)
    rows = math.ceil((ymax - ymin) / resolution)
    occupancy = np.zeros((rows, columns), dtype=np.uint8)
    edges = np.zeros((rows, columns, 2), dtype=np.bool_)

    def position(row, column):
        return (xmin + (column + .5) * resolution, ymin + (row + .5) * resolution)

    for row in range(rows):
        for column in range(columns):
            occupancy[row, column] = queries.is_pose_free(position(row, column))
        if progress:
            progress("poses", row + 1, rows)
    if not occupancy.any():
        raise ValueError("No navigable centers for this agent; inspect geometry and dimensions")
    for row in range(rows):
        for column in range(columns):
            if not occupancy[row, column]:
                continue
            start = position(row, column)
            for axis, (dy, dx) in enumerate(((0, 1), (1, 0))):
                y, x = row + dy, column + dx
                if y < rows and x < columns and occupancy[y, x]:
                    edges[row, column, axis] = queries.is_motion_free(start, position(y, x))
        if progress:
            progress("edges", row + 1, rows)
    labels = connected_components(occupancy, edges)
    return {
        "occupancy": occupancy,
        "edges": edges,
        "components": labels,
        "metadata": {
            "schema_version": "legoscene.navigation.v1",
            "config": config.model_dump(),
            "config_sha256": config.identity(),
            "origin_xy_m": [xmin, ymin],
            "elevation_m": queries.elevation,
            "resolution_m": resolution,
            "shape": [rows, columns],
            "axis_convention": "array[row=+Y, column=+X]; Z up; meters",
            "cell_semantics": "sampled cell center; follow edges.npy for checked motions",
            "occupancy_values": {"blocked": 0, "free": 1},
            "edge_axes": ["+X", "+Y"],
            "component_count": int(labels.max()),
            "component_sizes": np.bincount(labels[labels > 0]).tolist()[1:],
            "free_center_count": int(occupancy.sum()),
            "robot_traversal_verified": False,
        },
    }


def save_navigation_map(result, output, scene):
    from PIL import Image, ImageDraw

    output = Path(output)
    for name in ("occupancy", "edges", "components"):
        np.save(output / f"{name}.npy", result[name], allow_pickle=False)
    metadata = result["metadata"]
    xmin, ymin = metadata["origin_xy_m"]
    rows, columns = result["occupancy"].shape
    step = metadata["resolution_m"]
    palette = np.array([[35, 35, 35], [120, 190, 220], [240, 180, 100],
                        [160, 210, 140], [210, 150, 200], [220, 210, 130]], dtype=np.uint8)
    labels = result["components"]
    colors = np.where(labels > 0, 1 + (labels - 1) % (len(palette) - 1), 0)
    scale = max(1, math.ceil(600 / max(rows, columns)))
    image = Image.fromarray(palette[colors][::-1]).resize(
        (columns * scale, rows * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(image)
    for room in scene["rooms"]:
        vertices = room["vertices"]
        points = [((x - xmin) / step * scale, (rows - (y - ymin) / step) * scale)
                  for x, y in vertices + [vertices[0]]]
        draw.line(points, fill=(230, 230, 230), width=1)
    image.save(output / "preview.png")
    # Metadata is the completion marker; write it after all payloads and preview.
    save_json(output / "metadata.json", metadata)
