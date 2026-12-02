"""Adapt actual USD instances to VLNTube's bidirectionally unique goals."""

import hashlib
from itertools import combinations, product
import random

import numpy as np

from .vlntube import ObjectBounds, infer_spatial_relationship, find_bidirectionally_unique_objects_debug


BLACKLIST = ["ceiling", "doorsil", "ornament", "daily_equipment", "tooling", "unknown",
             "menorah", "celling", "chandelier"]


def surface_points(stage, path, count=7000):
    """Uniform area samples from visible world-space triangles, including instances."""
    from pxr import Usd, UsdGeom
    cache = UsdGeom.XformCache()
    triangles = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == "invisible" or imageable.ComputePurpose() not in {"default", "render"}:
            continue
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            indices = list(mesh.GetFaceVertexIndicesAttr().Get())
            faces, offset = [], 0
            for size in mesh.GetFaceVertexCountsAttr().Get():
                face = indices[offset:offset + size]
                faces.extend([face[0], face[i], face[i + 1]] for i in range(1, size - 1))
                offset += size
        elif prim.IsA(UsdGeom.Cube):
            half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
            vertices = np.asarray(list(product((-half, half), repeat=3)))
            faces = []
            for axis in range(3):
                for value in (-half, half):
                    ids = np.flatnonzero(vertices[:, axis] == value)
                    a, b, c, d = ids
                    faces.extend([[a, b, d], [a, d, c]])
        else:
            raise ValueError(f"Scene graph requires triangle or cube geometry: {prim.GetPath()}")
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        vertices = vertices @ matrix[:3, :3] + matrix[3, :3]
        triangles.extend(vertices[np.asarray(faces, dtype=int)])
    if not triangles:
        raise ValueError(f"No visible surface geometry for scene graph: {path}")
    triangles = np.asarray(triangles)
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    if not np.isfinite(areas).all() or areas.sum() <= 0:
        raise ValueError(f"Invalid surface geometry for scene graph: {path}")
    seed = int.from_bytes(hashlib.sha256(path.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    chosen = triangles[rng.choice(len(triangles), count, p=areas / areas.sum())]
    u, v = rng.random((2, count))
    u = np.sqrt(u)
    return ((1 - u)[:, None] * chosen[:, 0] + (u * (1 - v))[:, None] * chosen[:, 1]
            + (u * v)[:, None] * chosen[:, 2])


def build_scene_graph(stage, targets):
    graph, bounds = {}, {}
    for index, item in enumerate(targets):
        category = item["category"]
        key = f"{category}_{index:04d}/{item['instance_id'].rsplit('/', 1)[-1]}"
        cloud = surface_points(stage, item["prim_path"])
        low, high = cloud.min(axis=0), cloud.max(axis=0)
        graph[key] = {"category": category, "prim_path": item["prim_path"], "room": item["room_id"],
                      "position": ((low + high) / 2).tolist(), "min_points": low.tolist(),
                      "max_points": high.tolist(), "nearby_objects": {}}
        bounds[key] = ObjectBounds(cloud, low, high)
    for a, b in combinations(graph, 2):
        if graph[a]["room"] != graph[b]["room"]:
            continue
        ba, bb = bounds[a], bounds[b]
        gap = np.maximum(0, np.maximum(ba.min_point - bb.max_point, bb.min_point - ba.max_point))
        if np.linalg.norm(gap) > .5:
            continue
        relation_a, relation_b, distance = infer_spatial_relationship(ba, bb)
        if relation_a is not None:
            # As in VLNTube, each entry describes the OTHER object's relation to this one.
            graph[a]["nearby_objects"][b] = [relation_b, float(distance)]
            graph[b]["nearby_objects"][a] = [relation_a, float(distance)]
    return graph


def select_goals(targets, graph, seed):
    random.seed(seed)
    _, selected = find_bidirectionally_unique_objects_debug(
        graph, n=100000000, source_blacklist=BLACKLIST, target_blacklist=BLACKLIST)
    by_path = {item["prim_path"]: item for item in targets}
    goals = []
    for pair in selected["rel"] + selected["sem"]:
        target, reference = graph[pair["object_1_id"]], graph[pair["object_2_id"]]
        if target["category"] == reference["category"] or target["room"].split("_")[0].lower() in {"unknown", "wall", "other"}:
            continue
        goal_id = "goal_" + hashlib.sha256(str(sorted(pair.items())).encode()).hexdigest()[:24]
        goals.append({**by_path[target["prim_path"]], "goal_id": goal_id,
                      "relational_goal": {"target_id": target["prim_path"],
                                          "reference_id": reference["prim_path"],
                                          "reference_category": reference["category"],
                                          "relation": pair["object_1_relation_to_2"],
                                          "reverse_relation": pair["object_2_relation_to_1"]}})
    return goals
