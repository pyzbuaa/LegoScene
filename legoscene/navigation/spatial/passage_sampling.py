"""Sample opposite-side endpoint pairs for low passages on supported XYZ nodes."""
from collections import defaultdict
import re

import numpy as np

from .geometry import PASSAGE_ENDPOINT_BUFFER_M, overhead_height
from .surface_graph import MIN_TURN_SPACE_M, BodyEnvelope, Obstacles


# Independent of both the shared map's headroom and the standing controller.
PASSAGE_ENVELOPE = BodyEnvelope(half_extent_m=(.36, .36, .10), clearance_m=.02,
                                root_band_m=(.17, .265), root_height_m=.22)


def _table_root(path):
    """Identify the furniture instance, not its hull or an object placed on it."""
    parts = path.split("/")
    if "Objects" in parts:
        indices = [parts.index("Objects") + 1]
    else:
        indices = range(len(parts))
    for index in indices:
        if index >= len(parts):
            continue
        name = re.sub(r"([a-z])([A-Z])", r"\1_\2", parts[index]).lower()
        # LegoScene names include owner categories after the instance number,
        # e.g. decorative_bowl_0_coffee_table_0. Only use the primary category.
        category = re.split(r"(?:^|_)o\d+_", name, maxsplit=1)[-1]
        category = re.split(r"_?\d+(?:_|$)", category, maxsplit=1)[0].strip("_")
        if re.search(r"(?:^|_)(?:table|desk|coffeetable|workbench)$", category):
            return "/".join(parts[:index + 1])
    return None


def _pairs(points, axis, lower, upper, margin, minimum, maximum, rng=None):
    """Find opposing endpoints with a clear approach and exit on one raster line."""
    for sign in (1, -1):
        entry, exit_ = sorted((sign * lower[axis], sign * upper[axis]))
        progress = sign * points[:, axis]
        before = np.flatnonzero(progress <= entry - margin - PASSAGE_ENDPOINT_BUFFER_M + 1e-8)
        after = np.flatnonzero(progress >= exit_ + margin + PASSAGE_ENDPOINT_BUFFER_M - 1e-8)
        after = after[np.argsort(progress[after])]
        remaining = progress[after]
        for start in before[np.argsort(-progress[before])]:
            first = np.searchsorted(remaining, progress[start] + minimum - 1e-8)
            if first >= len(after):
                continue
            last = np.searchsorted(remaining, progress[start]+maximum+1e-8, side="right")
            if last <= first:
                continue
            # Vary both endpoints without entering the protected footprint.
            goal = after[first if rng is None else rng.randint(first,last)]
            length = progress[goal] - progress[start]
            if length > maximum + 1e-8:
                continue
            yield start, goal, length


def passage_candidates(positions, floor_nodes, objects, envelope, rng, *, min_path_m, max_path_m,
                       planning_obstacles=None, random_endpoints=False):
    """Propose straight crossings. The caller still plans and certifies the full route.

    All returned indices belong to the existing navigation graph. The footprint
    only narrows the search: a ray must hit a real overhead surface, and the
    entire swept volume must be collision-free, including legs and other props.
    """
    tables = defaultdict(list)
    for obj in objects:
        root = _table_root(obj["path"])
        if root is not None:
            tables[root].append(obj)
    floors = {floor: np.asarray(nodes, dtype=int) for floor, nodes in floor_nodes.items() if len(nodes)}
    levels = {floor: float(np.median(positions[nodes, 2])) for floor, nodes in floors.items()}
    obstacles = planning_obstacles if planning_obstacles is not None else Obstacles(objects, envelope)
    extent = envelope.inflated_half_extent
    roof = obstacles.upper[2]
    candidates = []
    for root, parts in sorted(tables.items()):
        lower = np.min([part["low"] for part in parts], axis=0)
        upper = np.max([part["high"] for part in parts], axis=0)
        floor = max((f for f, z in levels.items() if z <= lower[2] + .02),
                    key=levels.get, default=None)
        if floor is None or upper[2] <= levels[floor] + roof:
            continue
        # An empty upper floor must not make its furniture a target on the
        # next floor down, even if the support graph has matching XY nodes.
        owner = re.search(r"/Floor_(\d+)/", root)
        if owner and str(floor) != owner.group(1):
            continue
        ids = floors[floor]
        xyz = positions[ids]
        under = ((xyz[:, :2] >= lower[:2]) & (xyz[:, :2] <= upper[:2])).all(axis=1)
        if not under.any():
            continue
        triangles = np.concatenate([part["triangles"] for part in parts])
        middle = (lower + upper) / 2
        per_table = []
        for axis in (0, 1):
            side = 1 - axis
            for lateral in np.unique(xyz[under, side]):
                lane = ids[abs(xyz[:, side] - lateral) < 1e-7]
                points = positions[lane]
                center = points[np.argmin(abs(points[:, axis] - middle[axis]))]
                ceiling = overhead_height(triangles, center[:2], center[2])
                if ceiling is None or ceiling <= center[2] + roof:
                    continue
                for i, j, distance in _pairs(points, axis, lower, upper, extent[axis],
                                             min_path_m or 0., max_path_m, rng if random_endpoints else None):
                    start, goal = int(lane[i]), int(lane[j])
                    score = (round(abs(lateral - middle[side]), 6), round(distance, 6), rng.random_sample())
                    if random_endpoints:
                        score = (score[2], *score[:2])
                    per_table.append((score, dict(start=start, goal=goal, floor=floor, prim_path=root)))
        # Try one lane per table before spending the retry budget on variants.
        for rank, (score, pair) in enumerate(sorted(per_table, key=lambda item: item[0])):
            candidates.append(((rank, *score), pair))
    for _, pair in sorted(candidates, key=lambda item: item[0]):
        start, goal = pair["start"], pair["goal"]
        if obstacles.clearance(positions[[start]], positions[[goal]], MIN_TURN_SPACE_M).item():
            yield pair
