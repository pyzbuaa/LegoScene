"""MANSION annotation and bounding-box accessors."""
from typing import Any, Dict

from ...assets.models import normalize_label


def is_toilet(*labels):
    return any(word in {"toilet", "toilets", "toiletsuite", "urinal", "urinals", "commode", "wc"}
               for label in labels for word in normalize_label(str(label or "")).split())


def exclude_toilets(scene, database):
    """Remove toilet plans and instances, including selections restored from disk."""
    for room_id, plan in scene.get("object_selection_plan", {}).items():
        locations = scene.get("selected_objects", {}).get(room_id, {})
        excluded = {name for name in plan if is_toilet(name)}
        for entries in locations.values():
            for name, uid, *_ in entries:
                asset = database.get(uid, {})
                category = asset.get("category") if isinstance(asset, dict) else asset.category
                if is_toilet(name, uid, category):
                    excluded.add(name.rsplit("-", 1)[0])
        scene["object_selection_plan"][room_id] = {
            name: info for name, info in plan.items() if name not in excluded
        }
        for info in scene["object_selection_plan"][room_id].values():
            if "objects_on_top" in info:
                info["objects_on_top"] = [item for item in info["objects_on_top"]
                                          if not is_toilet(item.get("object_name"))]
            if info.get("paired_with") in excluded:
                info["paired_with"] = None
                info["placement_type"] = "single"
        for location, entries in locations.items():
            locations[location] = [item for item in entries if item[0].rsplit("-", 1)[0] not in excluded]
    return scene


def get_asset_metadata(obj_data: Dict[str, Any]):
    if "assetMetadata" in obj_data:
        return obj_data["assetMetadata"]
    elif "thor_metadata" in obj_data:
        return obj_data["thor_metadata"]["assetMetadata"]
    else:
        raise ValueError("Can not find assetMetadata in obj_data")


def get_annotations(obj_data: Dict[str, Any]):
    if "annotations" in obj_data:
        return obj_data["annotations"]
    else:
        # The assert here is just double-checking that a field that should exist does.
        assert "onFloor" in obj_data, f"Can not find annotations in obj_data {obj_data}"

        return obj_data


def get_bbox_dims(obj_data: Dict[str, Any]):
    am = get_asset_metadata(obj_data)

    bbox_info = am["boundingBox"]

    if "x" in bbox_info:
        return bbox_info

    if "size" in bbox_info:
        return bbox_info["size"]

    mins = bbox_info["min"]
    maxs = bbox_info["max"]

    return {k: maxs[k] - mins[k] for k in ["x", "y", "z"]}


def catalog_database(catalog):
    """Expose original annotation bounding boxes without loading retrieval models."""
    from ...assets.objaverse import ObjaverseThorCatalog, annotation_size

    if isinstance(catalog, ObjaverseThorCatalog):
        database = {}
        for uid, annotation in catalog.annotations.items():
            entry = dict(annotation)
            for flag in ("onFloor", "onWall", "onCeiling", "onObject"):
                entry.setdefault(flag, False)
            if "assetMetadata" not in entry and "thor_metadata" not in entry:
                size = annotation_size(annotation)
                if size is not None:
                    entry["assetMetadata"] = {"boundingBox": dict(zip("xyz", (size[0], size[2], size[1])))}
            database[uid] = entry
    else:
        database = {
            uid: {"category": r.category, "description": r.description,
                  "onFloor": r.placement_metadata.mount == "FLOOR",
                  "onWall": r.placement_metadata.mount == "WALL",
                  "onCeiling": r.placement_metadata.mount == "CEILING",
                  "onObject": r.placement_metadata.mount == "SURFACE",
                  "assetMetadata": {"boundingBox": dict(zip("xyz", (r.dimensions_m[0], r.dimensions_m[2], r.dimensions_m[1])))}}
            for uid, r in catalog.records.items() if r.dimensions_m is not None
        }
    return {uid: entry for uid, entry in database.items() if not is_toilet(uid, entry.get("category"))}
