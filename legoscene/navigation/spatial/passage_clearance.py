"""Floor-connected free volume for a measured, level under-table crossing.

The ground footprint comes from the existing route windows, including holes.
We re-evaluate the upper boundary directly against collision faces. A table
rail limits only the part of the passage beneath its projection.
"""

from collections import defaultdict

import numpy as np
import shapely as sh

from .environment import _parts
from .io import seal, verify_identity

EPS = 1e-7
SCHEMA = "legoscene.passage_clearance.3d.v1"


def _halfplane(bounds, eq):
    """Clip a box to a*x+b*y+c <= 0."""
    x0, y0, x1, y1 = bounds
    points = np.array([[x0 - 1, y0 - 1], [x1 + 1, y0 - 1], [x1 + 1, y1 + 1], [x0 - 1, y1 + 1]])
    out = []
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        va, vb = (v @ eq[:2] + eq[2] for v in (a, b))
        if va <= 0:
            out.append(a)
        if (va < 0 < vb) or (vb < 0 < va):
            out.append(a + (b - a) * va / (va - vb))
    return sh.Polygon(out) if len(out) >= 3 else sh.Polygon()


def _parts2d(region):
    if region.is_empty or region.area < 1e-11:
        return
    if region.geom_type != "Polygon":
        for g in sh.get_parts(region):
            yield from _parts2d(g)
    elif region.equals(region.convex_hull):
        yield region.convex_hull
    else:
        yield from sh.get_parts(sh.constrained_delaunay_triangles(region))


def _solid_section(triangles, level):
    """Fill a closed mesh's horizontal slice, including separate feet and holes."""
    a = np.asarray(triangles, dtype=float)
    b = np.roll(a, -1, axis=1)
    crosses = (a[:, :, 2] < level) != (b[:, :, 2] < level)
    a, b = a[crosses], b[crosses]
    if not len(a):
        return sh.Polygon()
    # A shared edge must give identical endpoints in both incident triangles,
    # even when their winding differs. Always interpolate from the lower end.
    swap = a[:, 2:] > b[:, 2:]
    low, high = np.where(swap, b, a), np.where(swap, a, b)
    t = (level - low[:, 2:]) / (high[:, 2:] - low[:, 2:])
    xy = low[:, :2] + t * (high[:, :2] - low[:, :2])
    segments = xy.reshape(-1, 2, 2)
    segments = segments[np.any(segments[:, 0] != segments[:, 1], axis=1)]
    return sh.build_area(sh.union_all(sh.linestrings(segments))) if len(segments) else sh.Polygon()


def _faces(objects, region, ground, top):
    """Separate objects resting on the support. Keep affine undersides above it."""
    blocked = []
    grouped = defaultdict(list)
    for obj in objects:
        if (
            obj["high"][2] <= ground + EPS
            or obj["low"][2] > top + EPS
            or not region.intersects(sh.box(*obj["low"][:2], *obj["high"][:2]))
        ):
            continue
        for index, (_, cloud) in enumerate(_parts([obj])):
            if index == 0 and len(cloud) == 3 and obj["closed"] and obj["low"][2] <= ground + EPS:
                # Triangulated legs only project their sides onto the floor.
                # Remove the solid interior too, even for feet sunk into the floor.
                blocked.append(_solid_section(obj["triangles"], ground + EPS))
            if cloud[:, 2].max() <= ground + EPS or cloud[:, 2].min() > top + EPS:
                continue
            if cloud[:, 2].min() <= ground + EPS:
                # A leg or a floor obstacle is a hole, never a new ground plane.
                shape = sh.MultiPoint(cloud[:, :2]).convex_hull
                blocked.append(shape if shape.area > 0 else shape.buffer(EPS))
                continue
            convex = len(cloud) > 3
            center = cloud.mean(axis=0)
            for tri in cloud.reshape(-1, 3, 3):
                n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                if abs(n[2]) < 1e-12:
                    # Zero-thickness hanging walls must still partition a crossing.
                    if not convex:
                        edge = sh.MultiPoint(tri[:, :2]).convex_hull.buffer(EPS)
                        grouped[(obj["path"], 0.0, 0.0, float(tri[:, 2].min()))].append(edge)
                    continue
                plane = np.r_[-n[:2] / n[2], n @ tri[0] / n[2]]
                if convex and center[2] < plane[:2] @ center[:2] + plane[2] - EPS:
                    continue
                poly = sh.Polygon(tri[:, :2])
                if poly.intersects(region):
                    grouped[(obj["path"], *np.round(plane, 10))].append(poly)
    free = region.difference(sh.union_all(blocked))
    faces = []
    for (name, *coeffs), polys in grouped.items():
        geom = sh.union_all(polys).intersection(free)
        if geom.area > 1e-11:
            faces.append((name, np.array(coeffs), geom))
    return free, faces


def _lower_envelope(faces):
    # At each XY retain only the first solid hit from the supporting floor.
    # A sloping beam and a board may exchange order inside their overlap.
    for i, (name, plane, footprint) in enumerate(faces):
        visible = footprint
        for j, (_, other, polygon) in enumerate(faces):
            if i == j or not visible.intersects(polygon):
                continue
            delta = other - plane
            if np.max(np.abs(delta)) <= 1e-9:
                if j > i:
                    continue
                cut = polygon
            elif not np.any(delta[:2]):
                # Parallel faces have constant ordering. A higher plane never
                # occludes this one, even for mixed geometry collections.
                if delta[2] > 0.:
                    continue
                cut = polygon
            else:
                clip = _halfplane(footprint.bounds, delta)
                if clip.is_empty:
                    continue
                cut = polygon.intersection(clip)
            if not cut.is_empty:
                visible = visible.difference(cut)
            if visible.is_empty:
                break
        if visible.area > 1e-11:
            yield name, plane, visible


def _prism(poly, plane, z0):
    xy = np.array(sh.orient_polygons(poly).exterior.coords)[:-1]
    xy = np.roll(xy, -np.lexsort((xy[:, 1], xy[:, 0]))[0], axis=0)
    edges = np.roll(xy, -1, axis=0) - xy
    normals = np.c_[edges[:, 1], -edges[:, 0]]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    heights = xy @ plane[:2] + plane[2] - z0
    if heights.min() <= 0 or not np.isfinite(heights).all():
        raise ValueError("Invalid floor-to-obstacle interval")
    A = np.vstack((np.c_[normals, np.zeros(len(xy))], [0.0, 0.0, -1.0], np.r_[-plane[:2], 1.0]))
    b = np.r_[np.einsum("ij,ij->i", xy, normals), -z0, plane[2]]
    bottom = np.c_[xy, np.full(len(xy), z0)]
    vertices = np.vstack([bottom, np.c_[xy, z0 + heights]])
    return {
        "footprint_xy_m": xy.tolist(),
        "vertices": vertices.tolist(),
        "A": A.tolist(),
        "b": b.tolist(),
        "floor_z_m": float(z0),
        "roof_plane": plane.tolist(),
        "height_range_m": [float(heights.min()), float(heights.max())],
    }


def passage_sections(objects, region, floor_z, object_top, prior=()):
    free, faces = _faces(objects, region, floor_z, object_top)
    for name, plane, area in _lower_envelope(faces):
        for polygon in _parts2d(area):
            if polygon.area > 1e-11:
                yield dict(_prism(polygon, plane, floor_z), obstacle_path=name, source="first_hit")
    # A slit may show no roof. Only reuse a previously certified low prism
    # there. Never import a room ceiling or fill the footprint of a leg.
    if prior:
        remaining = free.difference(sh.union_all([poly for _, _, poly in faces]))
        for old in sorted(prior, key=lambda x: -x["height_m"]):
            ceiling = floor_z + old["height_m"]
            if ceiling > object_top + EPS:
                continue
            shape = sh.Polygon(old["footprint_xy_m"])
            for patch in _parts2d(remaining.intersection(shape)):
                if patch.area > 1e-11:
                    yield dict(
                        _prism(patch, np.array([0.0, 0.0, ceiling]), floor_z),
                        obstacle_path=None,
                        source="prior_lower_bound",
                    )
            remaining = remaining.difference(shape)


def label_passage(nav, rows, objects, owner):
    """Add a dedicated environmental label, keeping approach and exit separate."""
    if nav["task"] != "under_table" or nav["state_count"] != len(rows):
        raise ValueError("Expected one aligned under-table episode")
    planes = np.array([c["support_plane"] for c in nav["cells"]])
    if not len(planes) or np.max(abs(planes[:, :2])) > EPS or np.ptp(planes[:, 2]) > EPS:
        raise ValueError("Requires one level support plane")
    z0 = float(planes[0, 2])
    target = [o for o in objects if o["path"] == owner or o["path"].startswith(owner + "/")]
    if not target:
        raise ValueError("Missing target collider")
    points = np.concatenate([o["triangles"].reshape(-1, 3) for o in target])
    region = sh.MultiPoint(points[:, :2]).convex_hull
    top = points[:, 2].max()
    route = {c["id"]: sh.Polygon(c["footprint_xy_m"]) for c in nav["cells"]}
    region = region.intersection(sh.union_all(list(route.values())))
    if region.area <= 0 or top <= z0:
        raise ValueError("Target does not intersect the supported route")
    cells, segments = [], []
    base = list(passage_sections(objects, region, z0, top, nav["cells"]))
    if not base:
        raise ValueError("No supported passage")
    for seg in nav["segments"]:
        footprint = sh.union_all([route[cid] for cid in seg["cell_ids"]])
        ids = []
        for c in base:
            area = sh.Polygon(c["footprint_xy_m"]).intersection(footprint)
            for part in _parts2d(area):
                if part.area < 1e-11:
                    continue
                name = f"OPEN{len(cells):05d}"
                item = _prism(part, np.array(c["roof_plane"]), z0)
                cells.append(
                    dict(
                        item,
                        id=name,
                        obstacle_path=c["obstacle_path"],
                        source=c["source"],
                        segment_index=seg["segment_index"],
                    )
                )
                ids.append(name)
        segments.append(
            {"segment_index": seg["segment_index"], "state_range": seg["state_range"], "cell_ids": ids}
        )
    spec = seal(
        {
            "schema_version": SCHEMA,
            "target": "floor_connected_free_volume",
            "source_navigation_identity": nav["identity"],
            "owner": owner,
            "floor_z_m": z0,
            "region_xy_m": sh.geometry.mapping(region),
            "segments": segments,
            "cells": cells,
        }
    )
    return spec, annotate_passage(spec, rows)


def annotate_passage(spec, rows):
    """Reconstruct state labels from portable geometry without reloading USD."""
    verify_identity(spec, SCHEMA)
    z0 = float(spec["floor_z_m"])
    region = sh.geometry.shape(spec["region_xy_m"])
    if not np.isfinite(z0) or region.is_empty or not region.is_valid or region.area <= 0:
        raise ValueError("Invalid passage region or support")
    segments = spec["segments"]
    lookup = {c["id"]: c for c in spec["cells"]}
    if not lookup or len(lookup) != len(spec["cells"]):
        raise ValueError("Missing or duplicate passage cells")
    footprints = {key: sh.Polygon(c["footprint_xy_m"]) for key, c in lookup.items()}
    seen = set()
    stop = 0
    for index, seg in enumerate(segments):
        start, end = seg["state_range"]
        if seg["segment_index"] != index or start != stop or not start < end <= len(rows):
            raise ValueError("Invalid passage segment range")
        for key in seg["cell_ids"]:
            if key in seen or key not in lookup or lookup[key]["segment_index"] != index:
                raise ValueError("Invalid passage cell assignment")
            seen.add(key)
        stop = end
    if stop != len(rows) or seen != set(lookup):
        raise ValueError("Incomplete passage states or cells")
    labels = []
    for i, r in enumerate(rows):
        if not 0 <= r["segment_index"] < len(segments):
            raise ValueError("Invalid navigation segment index")
        seg = segments[r["segment_index"]]
        j, k = seg["state_range"]
        if r["state_index"] != i or not j <= i < k:
            raise ValueError("State alignment error")
        xyz = np.asarray(r["root_xyz_m"])
        xy = sh.Point(xyz[:2])
        active = []
        for key in seg["cell_ids"]:
            c = lookup[key]
            if footprints[key].distance(xy) <= 1e-9:
                roof = float(np.array(c["roof_plane"]) @ np.r_[xyz[:2], 1.0])
                active.append((roof, key))
        hits = [(z, key) for z, key in active if lookup[key]["source"] == "first_hit"]
        if hits:
            active = hits
        valid = bool(active)
        roof = min(active)[0] if valid else None
        if valid:
            status = "measured_clearance" if hits else "prior_lower_bound"
        elif region.covers(xy):
            status = "no_certified_column"
        else:
            status = "outside_passage"
        labels.append(
            {
                "state_index": i,
                "time_s": r["time_s"],
                "root_xyz_m": r["root_xyz_m"],
                "segment_index": r["segment_index"],
                "status": status,
                "cell_ids": [key for z, key in active if z <= roof + EPS],
                "floor_z_m": z0,
                "ceiling_z_m": roof,
                "height_m": roof - z0 if valid else None,
                "height_mask": bool(hits and r["covered"] and z0 - EPS <= xyz[2] <= roof + EPS),
            }
        )
    return labels
