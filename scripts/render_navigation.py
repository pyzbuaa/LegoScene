"""Capture RGB, metric depth and goal visibility from saved navigation states in Isaac Sim."""

import argparse
import os
from pathlib import Path
import sys
import traceback

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.append(str(project_root / ".cache" / "isaac-python"))

from legoscene.navigation.config import ObservationConfig
from legoscene.navigation.observations import load_observation_inputs
from legoscene.scene.common import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="Completed v2 task directory")
    parser.add_argument("--config", required=True, help="Independent observation configuration JSON")
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--episode-id", action="append", help="Only capture this episode; may be repeated")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        parser.error("output directory already exists")
    config = ObservationConfig.model_validate_json(Path(args.config).read_text())
    inputs = load_observation_inputs(args.tasks, config, args.episode_id)
    from isaacsim import SimulationApp

    runtime = output.parent / (output.name + "-runtime")
    runtime.mkdir(parents=True, exist_ok=True)
    sys.argv = [sys.argv[0], "--portable-root", str(runtime)]
    width, height = config.camera.resolution
    app = SimulationApp({
        "headless": True, "renderer": "RayTracedLighting", "multi_gpu": False, "active_gpu": 0,
        "width": width, "height": height, "create_new_stage": False,
        "enable_crashreporter": False, "fast_shutdown": True,
        "extra_args": ["--/app/settings/persistent=false", "--/app/extensions/fsWatcherEnabled=false",
                       f"--/rtx/shaderDb/shaderCachePath={project_root / '.cache/isaac-shaders/shadercache'}",
                       f"--/rtx/shaderDb/driverShaderCachePath={project_root / '.cache/isaac-shaders/nv_shadercache'}",
                       f"--/log/file={runtime / 'observations.log'}"],
    })
    try:
        from legoscene.navigation.observations import render_observations

        report = render_observations(app, inputs, config, output)
        print(f"[Observations] Complete: {report['episode_count']} episodes, {report['frame_count']} frames → {output}", flush=True)
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            save_json(output / "failure.json", {"error": f"{type(error).__name__}: {error}"})
            traceback.print_exception(*sys.exc_info())
            sys.stderr.flush()
            os._exit(1)
        app.close()


if __name__ == "__main__":
    main()
