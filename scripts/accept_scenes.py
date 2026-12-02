"""Run fresh scene commands and inspect their outputs without editing running jobs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from legoscene.assets.config import PROJECT_ROOT, load_scene_config
from legoscene.scene.common import save_json


def code_snapshot():
    paths = sorted((PROJECT_ROOT / "legoscene").rglob("*.py")) + sorted((PROJECT_ROOT / "scripts").glob("*.py"))
    paths += [PROJECT_ROOT / "config/llm.json", PROJECT_ROOT / "config/scene.json"]
    return {str(p.relative_to(PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}


def inspect_scene(directory, floors):
    from pxr import Usd

    directory = Path(directory)
    result = {"errors": [], "layout_failures": [], "partial_rooms": [], "unreviewed_objects": [],
              "unrealized_rooms": [], "partition_repairs": []}
    errors = result["errors"]
    usd = directory / "scene.usda"
    if not usd.is_file():
        errors.append("missing_scene_usd")
    else:
        stage = Usd.Stage.Open(str(usd))
        if not stage or not stage.GetDefaultPrim():
            errors.append("unloadable_scene_usd")
        elif any(not stage.GetPrimAtPath(f"/World/Floor_{i}") for i in range(1, floors + 1)):
            errors.append("missing_floor")
    try:
        export = json.loads((directory / "scene.validation.json").read_text())
        if not export["passed"]:
            errors.append("export_validation_failed")
        if export["instance_count"] <= 0:
            errors.append("no_asset_instances")
        result["instance_count"] = export["instance_count"]
        result["physics_simulation_verified"] = export.get("physics_simulation_verified", False)
        layouts = json.loads((directory / "layout_validation.json").read_text())
        result["layout_failures"] = [i + 1 for i, row in enumerate(layouts) if not row["passed"]]
        errors.extend(f"floor_{i}_layout_validation_failed" for i in result["layout_failures"])
        for i in range(1, floors + 1):
            scene = json.loads((directory / f"floor_{i}/scene.json").read_text())
            result["unrealized_rooms"].extend({"floor": i, **row} for row in scene.get("unrealized_rooms", []))
            errors.extend(f"floor_{i}_unrealized_room:{row['id']}" for row in scene.get("unrealized_rooms", []))
            result["partition_repairs"].extend({"floor": i, **row} for row in scene.get("partition_repairs", []))
            if not scene.get("openings_validation", {}).get("passed", False):
                errors.append(f"floor_{i}_opening_connectivity_failed")
            result["partial_rooms"].extend({"floor": i, "room": room, "status": row["solver_status"]}
                                           for room, row in scene.get("layout_results", {}).items()
                                           if row["solver_status"] != "SUCCESS")
            result["unreviewed_objects"].extend(o["object_name"] for o in scene["floor_objects"] + scene["wall_objects"]
                                                 if o.get("semantic_review_status") == "UNREVIEWED_FALLBACK")
    except (OSError, ValueError, KeyError) as exc:
        errors.append(f"invalid_acceptance_artifact:{type(exc).__name__}:{exc}")
    result["passed"] = not errors
    result["scene_usd"] = str(usd)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-config", default="config/scene.json")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--output-dir", required=True, help="New directory; existing results are never overwritten")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    output = Path(args.output_dir).resolve()
    if output.exists():
        parser.error("output-dir must not already exist")
    settings = load_scene_config(args.scene_config)
    if settings.assets is None or settings.building is None:
        parser.error("acceptance requires an asset-backed building configuration")
    output.mkdir(parents=True)
    cases = []
    for i in range(args.count):
        config = settings.model_dump(mode="json", exclude_none=True)
        config["building"].update(output_dir=str(output / "runs"),
                                  outline_seed=(settings.building.outline_seed or 0) + i)
        path = output / f"scene_{i + 1:02}.json"
        save_json(path, config)
        cases.append(path)
    snapshot = code_snapshot()
    report = {"requested": args.count, "code_sha256": snapshot, "runs": [], "passed": False}
    report_path = output / "acceptance.json"
    save_json(report_path, report)
    for i, config in enumerate(cases, 1):
        if code_snapshot() != snapshot:
            raise ValueError("Source/configuration changed during acceptance; start a fresh batch")
        name = f"acceptance_{i:02}"
        command = [sys.executable, str(PROJECT_ROOT / "scripts/run.py"), "--scene-config", str(config), "--until", "usd"]
        env = {**os.environ, "PORTABLE_RUN_NAME": name, "PORTABLE_NO_TIMESTAMP": "1", "PYTHONUNBUFFERED": "1",
               "PORTABLE_OUTLINE_KEY": name}
        started = time.monotonic()
        log = output / f"scene_{i:02}.log"
        print(json.dumps({"starting": i, "log": str(log), "command": command}), flush=True)
        with log.open("w") as stream:
            process = subprocess.run(command, cwd=PROJECT_ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        run = {"number": i, "command": command, "exit_code": process.returncode,
               "elapsed_s": time.monotonic() - started, "log": str(log)}
        if process.returncode == 0:
            run.update(inspect_scene(output / "runs" / name, settings.building.floors))
        else:
            run.update(passed=False, errors=["generation_command_failed"])
        report["runs"].append(run)
        save_json(report_path, report)
        print(json.dumps(run), flush=True)
        if not run["passed"]:
            raise SystemExit(1)
    report["code_unchanged"] = code_snapshot() == snapshot
    report["passed"] = len(report["runs"]) == args.count and all(r["passed"] for r in report["runs"]) and report["code_unchanged"]
    save_json(report_path, report)
    print(report_path, flush=True)


if __name__ == "__main__":
    main()
