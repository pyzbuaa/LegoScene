"""Resolve batch sources to one entry per building before choosing a split."""
import math
import os
from pathlib import Path
import re

from .dataset import SPLITS, split_assignment
from .io import read, safe_id
from .pipeline import load_map
from .surface_pipeline import PLANNER


def _path(base, value, *, directory=False):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty path, got {value!r}")
    path = (base / Path(value).expanduser()).resolve()
    if directory:
        if not path.is_dir():
            raise ValueError(f"Missing directory: {path}")
    elif not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty file: {path}")
    return path


def _levels(rows, key, source):
    levels = {}
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Missing floor levels in {source}")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"Invalid floor metadata in {source}")
        index, elevation = row.get("floor_index"), row.get(key)
        if type(index) is not int or index in levels:
            raise ValueError(f"Invalid or duplicate floor index {index} in {source}")
        if type(elevation) not in (float, int) or not math.isfinite(elevation):
            raise ValueError(f"Invalid floor elevation in {source}")
        levels[index] = elevation
    heights = [levels[index] for index in sorted(levels)]
    if any(b - a <= .05 for a, b in zip(heights, heights[1:])):
        raise ValueError(f"Floor elevations must increase by more than 5 cm in {source}")
    return levels


def _building(usd):
    folder = usd.parent
    floors = [str(child / "scene.json") for child in sorted(folder.iterdir())
              if child.is_dir() and re.fullmatch(r"floor_\d+", child.name)]
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", folder.name).strip("_-")
    return {"id": safe_id(name), "usd": str(usd), "floors": floors}


def _accepted(report):
    data = read(report)
    runs = data.get("runs") if isinstance(data, dict) else None
    if not isinstance(runs, list):
        raise ValueError(f"Invalid acceptance runs in {report}")
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError(f"Invalid acceptance entry in {report}")
        if run.get("passed") is True and run.get("exit_code", 0) == 0 and not run.get("errors"):
            yield _building(_path(report.parent, run.get("scene_usd")))


def _discover(root):
    for folder, children, files in os.walk(root):
        directory = Path(folder)
        children.sort()
        if "acceptance.json" in files:
            children.clear()
            entries = _accepted(directory / "acceptance.json")
        elif "scene.usda" in files and any(re.fullmatch(r"floor_\d+", name) for name in children):
            children.clear()
            entries = [_building(directory / "scene.usda")]
        else:
            continue
        split_names = set(directory.relative_to(root).parts).intersection(SPLITS)
        if len(split_names) > 1:
            raise ValueError(f"Ambiguous scene split in {directory}")
        for entry in entries:
            if split_names:
                entry["split"] = next(iter(split_names))
            yield entry


def _resolve_entry(entry, base):
    if not isinstance(entry, dict):
        raise ValueError("Every scene must be an object")
    navigation = None
    if "navigation" in entry:
        if "usd" in entry or "floors" in entry:
            raise ValueError("A navigation map already defines its USD and floors")
        navigation, meta = load_map(_path(base, entry["navigation"], directory=True))
        if meta.get("planner") != PLANNER or "support_graph.npz" not in meta["output_sha256"]:
            raise ValueError(f"Expected an XYZ support graph in {navigation}")
        name = safe_id(meta["scene_id"])
        if entry.get("id", name) != name:
            raise ValueError(f"Building ID must match navigation scene_id {name}")
        usd = _path(navigation, meta["scene_usd"])
        files = meta.get("semantic_scene_files", [])
        levels = _levels(meta["levels"], "ground_elevation_m", navigation)
        base = navigation
    else:
        name = safe_id(entry.get("id"))
        usd = _path(base, entry.get("usd"))
        files = entry.get("floors")
        levels = None
    if not isinstance(files, list) or (not files and navigation is None):
        raise ValueError(f"Expected a list of floor scene files for {name}")
    paths = [_path(base, value) for value in files]
    if paths:
        rows = [read(path) for path in paths]
        declared = _levels(rows, "elevation_m", name)
        for path, index in zip(paths, declared):
            folder = re.fullmatch(r"floor_(\d+)", path.parent.name)
            if folder and int(folder.group(1)) != index:
                raise ValueError(f"Floor index disagrees with folder: {path}")
        if levels is None:
            levels = declared
        elif any(i not in levels or abs(levels[i] - z) > .005 for i, z in declared.items()):
            raise ValueError(f"Floor metadata disagrees with navigation elevations for {name}")
        paths = [path for _, path in sorted(zip(declared, paths))]
    return {"id": name, "usd": str(usd), "floors": [str(p) for p in paths],
            "navigation": str(navigation) if navigation else None, "levels": sorted(levels)}


def resolve_scenes(spec: dict, base: Path) -> list[dict]:
    """Read explicit scenes, passed acceptance runs or a tree of generated buildings.

    Paths are relative to the batch config, except references inside a report or
    navigation map. Validate the entire inventory before filtering by split.
    """
    base = Path(base).resolve()
    requested = spec.get("split", "train")
    if requested not in SPLITS:
        raise ValueError(f"Unknown collection split: {requested}")
    if not isinstance(spec.get("scenes", []), list):
        raise ValueError("scenes must be a list")
    entries = list(spec.get("scenes", []))
    if "acceptance" in spec:
        entries.extend(_accepted(_path(base, spec["acceptance"])))
    if "scene_root" in spec:
        entries.extend(_discover(_path(base, spec["scene_root"], directory=True)))
    scenes, sources = {}, set()
    for entry in entries:
        scene = _resolve_entry(entry, base)
        name, usd = scene["id"], Path(scene["usd"])
        # A raycast wrapper and its original USD represent the same building.
        preparation = usd.parent / "preparation.json"
        if scene["navigation"] and preparation.is_file():
            usd = _path(usd.parent, read(preparation)["source_usd"])
        if name in scenes or usd in sources:
            raise ValueError(f"Duplicate building {name} or source {usd}")
        sources.add(usd)
        if "split" in entry:
            if entry["split"] not in SPLITS:
                raise ValueError(f"Invalid split for {name}")
            scene["split"] = entry["split"]
        scenes[name] = scene

    splits = spec.get("scene_splits")
    if isinstance(splits, str):
        splits = read(_path(base, splits))
    if "scene_splits" in spec:
        if not isinstance(splits, dict) or not all(isinstance(v, list) for v in splits.values()):
            raise ValueError("scene_splits must contain lists of building IDs")
        for names in splits.values():
            for name in names:
                safe_id(name)
        assigned = split_assignment(scenes, splits)
        for name, scene in scenes.items():
            if scene.setdefault("split", assigned[name]) != assigned[name]:
                raise ValueError(f"Conflicting split for {name}")
    else:
        for scene in scenes.values():
            scene.setdefault("split", "train")
    selected = [scene for scene in scenes.values() if scene["split"] == requested]
    if not selected:
        raise ValueError(f"No buildings selected for split {requested}")
    return selected
