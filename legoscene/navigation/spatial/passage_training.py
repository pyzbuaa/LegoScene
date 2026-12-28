"""Route-local environment geometry for a confirmed under-table crossing.

Keep the source navigation labels intact for both v1 and v2. In the
training stream, replace only the footprint of the crossed furniture. The
entry and exit stay in the same world frame, episode and time sequence.
"""

import numpy as np
import shapely as sh

from .io import seal
from .passage_clearance import EPS, _parts2d, _prism, annotate_passage, label_passage

__all__ = ["PATHS", "SCHEMA", "compose_training", "label_passage"]

SCHEMA = "legoscene.navigation_corridor.passage.3d.v1"
PATHS = {
    "passage_corridor": "passage_corridor.json",
    "training_corridor": "training_corridor.json",
    "training_annotations": "training_annotations.jsonl",
}


def _training_cell(piece, segment, origin):
    """Preserve a conservative scalar for readers that do not evaluate sloped roofs."""
    xy = np.asarray(piece["footprint_xy_m"])
    tangent = np.asarray(segment["tangent_xy"], float)
    if np.linalg.norm(tangent) < EPS:
        tangent = np.array([1.0, 0.0])
    tangent = tangent / np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    # Preserve v1 byte-for-byte for existing portable archives.
    info = {}
    if "width_mode" in segment:
        info["ceiling_plane"] = piece["roof_plane"]
        if origin in ("first_hit", "prior_lower_bound"):
            info["ceiling_limited"] = origin == "first_hit"
            info["clearance_is_lower_bound"] = origin == "prior_lower_bound"
    return dict(
        piece,
        **info,
        source=origin,
        support_plane=[0.0, 0.0, piece["floor_z_m"]],
        height_m=piece["height_range_m"][0],
        length_xy_m=float(np.ptp(xy @ tangent)),
        width_m=float(np.ptp(xy @ normal)),
    )


def _opening_support(piece, parents):
    """Record the source support footprints without assuming a shared roof.

    The measured underside may be higher than every original conservative
    environment box. A single parent is only valid if it contains the whole
    new polytope. Per-state environment_cell_id remains the original support.
    """
    polygon = sh.Polygon(piece["footprint_xy_m"])
    vertices = np.asarray(piece["vertices"])
    supporting = set()
    containing = set()
    for parent, footprint in parents:
        if polygon.intersection(footprint).area <= 0:
            continue
        key = parent["environment_cell_id"]
        supporting.add(key)
        if (vertices @ np.asarray(parent["A"]).T <= np.asarray(parent["b"]) + EPS).all():
            containing.add(key)
    if not supporting and polygon.area > 0. and polygon.is_valid:
        # A very thin triangle on a shared edge can give a zero-area overlay
        # even when its interior belongs to a convex route footprint. Prove
        # containment directly, without buffering either polygon or changing
        # the measured roof. Only tolerate roundoff at the vertex coordinates.
        xy = np.asarray(piece["footprint_xy_m"])
        tol = min(1.e-10, 16 * np.spacing(max(1., np.abs(xy).max())))
        points = sh.points(xy)
        for parent, footprint in parents:
            if (not footprint.is_valid or not footprint.equals(footprint.convex_hull)
                    or not footprint.contains(polygon.centroid)
                    or not np.all(sh.distance(footprint, points) <= tol)):
                continue
            key = parent["environment_cell_id"]
            supporting.add(key)
            if (vertices @ np.asarray(parent["A"]).T <= np.asarray(parent["b"]) + EPS).all():
                containing.add(key)
    if not supporting:
        raise ValueError("Missing passage support in this navigation segment")
    return {"environment_cell_ids": sorted(supporting), "environment_cell_id": min(containing, default=None)}


def _outside(original, region, segment):
    """Never reintroduce the former room-height volume across a tabletop or leg."""
    footprint = sh.Polygon(original["footprint_xy_m"])
    if not footprint.intersects(region):
        yield original
        return
    remaining = footprint.difference(region)
    z0 = original["support_plane"][2]
    plane = np.asarray(original.get("ceiling_plane", [0.0, 0.0, z0 + original["height_m"]]))
    for j, polygon in enumerate(_parts2d(remaining)):
        if polygon.area <= 1e-11:
            continue
        piece = _prism(polygon, plane, z0)
        yield dict(
            original, **_training_cell(piece, segment, "approach_or_exit"), id=f"{original['id']}_OUT{j}"
        )


def _validate_binding(nav, passage, owner):
    if (
        not owner
        or passage["owner"] != owner
        or nav["task"] != "under_table"
        or passage["source_navigation_identity"] != nav["identity"]
    ):
        raise ValueError("Wrong passage, route or target table")
    region = sh.geometry.shape(passage["region_xy_m"])
    spans = {s["segment_index"]: s["state_range"] for s in nav["segments"]}
    if spans != {s["segment_index"]: s["state_range"] for s in passage["segments"]}:
        raise ValueError("Wrong passage window alignment")
    if any(
        not np.allclose(c["support_plane"], [0.0, 0.0, passage["floor_z_m"]], atol=EPS, rtol=0)
        for c in nav["cells"]
    ):
        raise ValueError("Passage support differs from navigation support")
    footprints = {c["id"]: sh.Polygon(c["footprint_xy_m"]) for c in nav["cells"]}
    if not sh.union_all(list(footprints.values())).buffer(EPS).covers(region):
        raise ValueError("Passage region exceeds the navigation route")
    windows = {
        s["segment_index"]: sh.union_all([footprints[i] for i in s["cell_ids"]]).buffer(EPS)
        for s in nav["segments"]
    }
    bound = region.buffer(EPS)
    for c in passage["cells"]:
        xy = sh.Polygon(c["footprint_xy_m"])
        z0 = c["floor_z_m"]
        if (
            c["source"] not in ("prior_lower_bound", "first_hit")
            or bool(c["obstacle_path"]) != (c["source"] == "first_hit")
            or abs(z0 - passage["floor_z_m"]) > EPS
            or not xy.is_valid
            or not xy.equals(xy.convex_hull)
            or not bound.covers(xy)
            or not windows[c["segment_index"]].covers(xy)
        ):
            raise ValueError("Invalid passage cell or incorrect footprint")
        expected = _prism(xy, np.asarray(c["roof_plane"]), z0)
        for key in ("A", "b", "height_range_m", "vertices"):
            if not np.allclose(c[key], expected[key], atol=1e-8, rtol=0):
                raise ValueError("Inconsistent passage plane or vertices")
    return region


def compose_training(nav, rows, passage, owner):
    """Rebuild both training files using just the portable source labels."""
    labels = annotate_passage(passage, rows)
    region = _validate_binding(nav, passage, owner)
    original = {c["id"]: c for c in nav["cells"]}
    opening = {c["id"]: c for c in passage["cells"]}
    cells, segments, training_rows = [], [], []
    for seg, local in zip(nav["segments"], passage["segments"], strict=True):
        i, j = seg["state_range"]
        pieces = [p for key in seg["cell_ids"] for p in _outside(original[key], region, seg)]
        if "width_mode" in seg and local["cell_ids"]:
            parents = [(original[k], sh.Polygon(original[k]["footprint_xy_m"])) for k in seg["cell_ids"]]
        for key in local["cell_ids"]:
            c = opening[key]
            piece = _training_cell(c, seg, c["source"])
            if "width_mode" in seg:
                piece.update(_opening_support(c, parents))
            pieces.append(piece)
        members = [[] for _ in range(i, j)]
        xyz = np.array([r["root_xyz_m"] for r in rows[i:j]])
        for c in pieces:
            inside = (xyz @ np.array(c["A"]).T <= np.array(c["b"]) + 1e-7).all(axis=1)
            for offset in np.flatnonzero(inside):
                if rows[i + offset]["covered"]:
                    members[offset].append(c["id"])
        for index, hits in enumerate(members, i):
            before, label = rows[index], labels[index]
            if label["height_mask"] and not set(hits).intersection(label["cell_ids"]):
                raise ValueError("Passage target lost its supporting training cell")
            # The passage measurement is undefined outside the furniture.
            # Retain the v2 environment ceiling at the approach and exit.
            ceiling = {"ceiling_z_m": label["ceiling_z_m"]}
            if "width_mode" in seg:
                if label["status"] == "outside_passage":
                    ceiling = {}
                else:
                    ceiling["ceiling_limited"] = label["status"] == "measured_clearance"
            training_rows.append(
                dict(
                    before,
                    **ceiling,
                    containing_cell_ids=hits,
                    covered=bool(hits),
                    height_m=label["height_m"],
                    height_mask=label["height_mask"],
                    height_status=label["status"],
                    floor_z_m=label["floor_z_m"],
                    height_cell_ids=label["cell_ids"],
                )
            )
        segments.append(dict(seg, cell_ids=[c["id"] for c in pieces]))
        cells.extend(pieces)
    if not any(row["height_mask"] for row in training_rows):
        raise ValueError("No confirmed overhead heights for the recorded crossing")
    payload = {k: v for k, v in nav.items() if k not in {"identity", "schema_version", "cells", "segments"}}
    return seal(
        dict(
            payload,
            schema_version=SCHEMA,
            passage_identity=passage["identity"],
            segments=segments,
            cells=cells,
        )
    ), training_rows
