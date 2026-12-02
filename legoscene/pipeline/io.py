"""Persist the scene snapshot emitted by MANSION's floorplan aggregation."""

import json
import shutil
from pathlib import Path


def save_scene_snapshot(scene, artifacts_dir, stage):
    path = Path(artifacts_dir) / f"scene_{stage}.json"
    path.write_text(json.dumps(scene, indent=4), encoding="utf-8")
    return str(path)


def publish_floorplan_outputs(state):
    """Save per-floor inputs and previews outside the temporary working tree."""
    output = state.portable.get("output_run_dir")
    if not output or state.portable.get("root_run_dir") != str(Path(output) / "temp"):
        return state
    root = Path(output)
    work = root / "temp"
    program = state.portable.get("program_json")
    if program and Path(program).name == "building_program.json" and Path(program).is_file():
        target = root / "building_program.json"
        shutil.copyfile(program, target)
        state.portable["program_json"] = str(target)
        state.config.portable_program_json_path = str(target)
    paths = {}
    results = state.portable.get("per_floor_results", {})
    for index, info in results.items():
        source = Path(info["floorplan_json"])
        if source.is_file():
            target = root / f"floor_{index}" / "floorplan.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            paths.setdefault(str(source), str(target))
            info["floorplan_json"] = str(target)
    if state.portable.get("floorplan_json") in paths:
        state.portable["floorplan_json"] = paths[state.portable["floorplan_json"]]
    if "floorplan_jsons" in state.portable:
        state.portable["floorplan_jsons"] = {int(index): info["floorplan_json"] for index, info in results.items()}
    images = {}
    for source in work.rglob("*.png"):
        target = root / source.relative_to(work)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        images[str(source)] = str(target)
    for key, value in state.portable.items():
        if isinstance(value, str) and value in images:
            state.portable[key] = images[value]
    for info in results.values():
        if info.get("final_png") in images:
            info["final_png"] = images[info["final_png"]]
    if state.config.portable_layout_png_path in images:
        state.config.portable_layout_png_path = images[state.config.portable_layout_png_path]
    state.portable["root_run_dir"] = str(root)
    return state
