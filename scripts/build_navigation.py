"""Build a fixed-posture single-floor map using Isaac Sim's python.sh."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.append(str(project_root / ".cache" / "isaac-python"))

from legoscene.assets.artvip import file_hash
from legoscene.navigation.config import load_navigation_config
from legoscene.scene.common import save_json


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, help="Generated floor_<n>/scene.json")
    parser.add_argument("--usd", required=True, help="Final composed scene.usda")
    parser.add_argument("--config", required=True, help="Agent and navigation configuration JSON")
    parser.add_argument("--output", required=True, help="New output directory; existing directories are refused")
    return parser.parse_args()


def generate(stage, scene, config):
    from legoscene.navigation.grid import build_navigation_map
    from legoscene.navigation.queries import physics_queries
    last_update = time.monotonic()

    def progress(phase, completed, total):
        nonlocal last_update
        if completed == total or time.monotonic() - last_update >= 10:
            print(f"[Navigation] {phase}: {completed}/{total} rows", flush=True)
            last_update = time.monotonic()

    with physics_queries(stage, scene, config) as queries:
        result = build_navigation_map(queries, config, progress=progress)
        result["metadata"].update(queries.metadata)
    return result


def main():
    args = parse_args()
    scene_path, usd_path = Path(args.scene).resolve(), Path(args.usd).resolve()
    scene = json.loads(scene_path.read_text())
    config = load_navigation_config(args.config)
    if not usd_path.is_file():
        raise ValueError(f"Missing scene USD: {usd_path}")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    runtime = output / "runtime"
    runtime.mkdir()
    sys.argv = [sys.argv[0], "--portable-root", str(runtime)]
    app = SimulationApp({
        "headless": True, "multi_gpu": False, "active_gpu": 0,
        "create_new_stage": False,
        "enable_crashreporter": False, "fast_shutdown": True,
        "extra_args": ["--/app/settings/persistent=false", "--/app/extensions/fsWatcherEnabled=false",
                       f"--/log/file={runtime / 'navigation.log'}"],
    })
    try:
        from pxr import Usd, UsdUtils
        from legoscene.navigation.grid import save_navigation_map

        _, _, unresolved = UsdUtils.ComputeAllDependencies(str(usd_path))
        if unresolved:
            raise ValueError(f"Unresolved USD dependencies: {unresolved}")
        stage = Usd.Stage.Open(str(usd_path))
        if not stage:
            raise ValueError(f"Could not open scene USD: {usd_path}")
        identities = {str(layer.realPath): file_hash(Path(layer.realPath))
                      for layer in stage.GetUsedLayers() if layer.realPath}
        scene_hash = file_hash(scene_path)
        result = generate(stage, scene, config)
        if scene_hash != file_hash(scene_path) or any(file_hash(Path(path)) != value for path, value in identities.items()):
            raise ValueError("Input scene changed during navigation generation")
        result["metadata"].update(
            scene_json=str(scene_path), scene_json_sha256=scene_hash,
            scene_usd=str(usd_path), usd_layer_sha256=identities,
            floor_index=scene["floor_index"],
        )
        save_navigation_map(result, output, scene)
        print(f"[Navigation] Saved {result['metadata']['free_center_count']} free centers to {output}", flush=True)
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            save_json(output / "failure.json", {"error": f"{type(error).__name__}: {error}"})
            print(f"[Navigation failed] {error}", file=sys.stderr, flush=True)
            # Isaac Sim fast shutdown exits with zero; preserve failure status.
            os._exit(1)
        app.close()


if __name__ == "__main__":
    main()
