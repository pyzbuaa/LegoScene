"""Offline ArtVIP geometry evidence and explicitly inferred multiview semantics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .models import AssetRecord
from .artvip import file_hash
from .usd import require_usd
from .views import FRONT_BY_VIEW, load_render_views, view_folder
from ..scene.common import ask_json, save_json


def mesh_triangles(record, root):
    _, Usd, UsdGeom, _ = require_usd()
    path = Path(root) / record.usd_path
    if file_hash(path) != record.content_hash:
        raise ValueError(f"Source changed since registration: {record.asset_id}")
    if record.geometry_metadata is None or record.checks.get("geometry") != "PASSED":
        raise ValueError(f"Asset needs offline measurement: {record.asset_id}")
    stage = Usd.Stage.Open(str(path))
    geometry = record.geometry_metadata
    transform = np.asarray(geometry.source_to_canonical).reshape(4, 4)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    triangles = []
    root_prim = stage.GetPrimAtPath(geometry.source_prim_path)
    for prim in Usd.PrimRange(root_prim):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable.ComputeVisibility() == "invisible" or imageable.ComputePurpose() not in {
            "default",
            "render",
        }:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        if points is None:
            continue
        world = cache.GetLocalToWorldTransform(prim)
        vertices = np.asarray([world.Transform(point) for point in points], dtype=float)
        canonical = vertices @ transform[:3, :3].T + transform[:3, 3]
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        offset = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face = list(indices[offset : offset + count])
            offset += count
            for index in range(1, count - 1):
                triangle = canonical[[face[0], face[index], face[index + 1]]]
                if mesh.GetOrientationAttr().Get() == "leftHanded":
                    triangle = triangle[[0, 2, 1]]
                triangles.append(triangle)
    if not triangles:
        raise ValueError(f"No visible triangle geometry: {record.asset_id}")
    return np.asarray(triangles)


def support_surfaces(triangles):
    """Horizontal upward triangles, grouped by measured height; never bbox tops."""
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    selected = (lengths > 1e-10) & (normals[:, 2] > 0.995 * lengths)
    groups = {}
    for triangle in triangles[selected]:
        if np.ptp(triangle[:, 2]) > 0.0001:
            continue
        height = float(np.mean(triangle[:, 2]))
        if height < 0.15:
            continue
        groups.setdefault(round(height / 0.001), []).append(
            (Polygon(triangle[:, :2]), float(triangle[:, 2].max()))
        )
    surfaces = []
    for key, parts in groups.items():
        union = unary_union([part[0] for part in parts])
        height = max(part[1] for part in parts)
        polygons = list(union.geoms) if union.geom_type == "MultiPolygon" else [union]
        for polygon in polygons:
            if polygon.geom_type == "Polygon" and polygon.area >= 0.015:
                surfaces.append(
                    {
                        "z_m": height,
                        "polygon_m": list(map(list, polygon.exterior.coords)),
                        "holes_m": [list(map(list, ring.coords)) for ring in polygon.interiors],
                        "source": "measured_upward_triangles",
                    }
                )
    return sorted(surfaces, key=lambda item: (-item["z_m"], -Polygon(item["polygon_m"]).area))


def validate_annotation(value):
    if value["mount"] not in {"FLOOR", "WALL", "CEILING", "SURFACE", "FREE"}:
        raise ValueError("Invalid mount")
    if "functional_front_axis" in value:
        raise ValueError("Return front_view_id only; the axis is derived by the program")
    if value["front_view_id"] not in {*FRONT_BY_VIEW, None}:
        raise ValueError("Invalid front view; choose A/B/C/D or null, never E/F")
    if not isinstance(value["category"], str) or not value["category"].strip():
        raise ValueError("Category required")
    if not isinstance(value["description"], str) or not isinstance(value["reason"], str):
        raise ValueError("Description and visible evidence reasoning are required")
    if not 0 <= float(value["confidence"]) <= 1 or not isinstance(value["symmetric"], bool):
        raise ValueError("Invalid semantic confidence/symmetry")


def annotate_record(record, root, llm, output_dir):
    import json

    folder = view_folder(record, output_dir)
    images, rendering = load_render_views(record, root, output_dir)
    triangles = mesh_triangles(record, root)
    prompt = """Inspect these SIX SEPARATE images in order A, B, C, D, E, F. Each image has a View label.
They show the same static asset with source materials, orthographic cameras and consistent lighting.
A/B/C/D are opposite horizontal views; E/F are elevated diagonal views for understanding geometry only.
Determine category, geometry/function description, and installation FLOOR/WALL/CEILING/SURFACE/FREE.
Choose front_view_id: the ONE image among A/B/C/D that looks straight at the FUNCTIONAL FRONT.
For chairs/sofas this is the view from the direction a seated user faces (open seat toward the camera);
for desks it is the normal user's approach/leg-access side; for storage it is the door/drawer operation side;
for toilets it is the view from the direction the seated user faces.
Return null if there is no unique horizontal functional front or evidence is insufficient. Do not choose E/F.
Describe visible evidence BEFORE choosing the final view. Do not output coordinates, axes or rotation angles.
Source materials may provide appearance cues, but do not invent material composition or concealed mechanisms.
A visually symmetric shape can still have a functional front; distinguish this from genuine front ambiguity.
Return ONLY JSON:
{"category":"standard English category", "description":"visible geometry/function and supported appearance",
"mount":"FLOOR", "reason":"visible evidence and ambiguity", "front_view_id":"A|B|C|D or null",
"confidence":0.9, "symmetric":false}.
This is automated inferred evidence, not human verification. Source identity:\n"""
    prompt += json.dumps(
        {
            "asset_id": record.asset_id,
            "sha256": record.content_hash,
            "path_category": record.category,
            "dimensions_m": record.dimensions_m,
            "appearance": rendering["appearance"],
        }
    )

    evidence = ask_json(llm, prompt, folder / "response.json", validate_annotation, images=images)
    axis = FRONT_BY_VIEW.get(evidence["front_view_id"])
    evidence = {**evidence, "functional_front_axis": axis, "front_axis_source": "view_id_mapping",
                "render_manifest": str((folder / "render.json").resolve())}
    save_json(folder / "annotation.json", evidence)
    placement = record.placement_metadata.model_dump()
    placement.update(mount=evidence["mount"], mount_source="multiview_vlm",
                     functional_front_axis=None, front_source="unknown", front_review_status="UNREVIEWED")
    if axis is not None and float(evidence["confidence"]) >= 0.8:
        placement.update(functional_front_axis=axis, front_source="multiview_vlm",
                         front_review_status="AUTO_REVIEWED")
    geometry = record.geometry_metadata.model_dump()
    geometry["support_surfaces"] = support_surfaces(triangles)
    return AssetRecord.model_validate(
        {
            **record.model_dump(),
            "description": evidence["description"],
            "category": evidence["category"],
            "category_source": "multiview",
            "annotation_evidence": str((folder / "annotation.json").resolve()),
            "placement_metadata": placement,
            "geometry_metadata": geometry,
        }
    )
