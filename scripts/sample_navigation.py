"""Sample object-goal tasks with heading-aware action A* and PhysX checks."""

import argparse
import os
from pathlib import Path
import sys

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))
sys.path.append(str(project_root / ".cache" / "isaac-python"))

from legoscene.assets import AssetCatalog
from legoscene.assets.artvip import file_hash
from legoscene.navigation.config import NavigationConfig, ObservationConfig
from legoscene.scene.common import save_json
from legoscene.navigation.sampling import (
    SamplingConfig, collect_targets, load_sampling_inputs, sample_tasks, save_tasks,
)
from legoscene.navigation.goals import build_scene_graph, select_goals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--navigation", required=True, help="Completed navigation map directory")
    parser.add_argument("--config", required=True, help="Task sampling JSON configuration")
    parser.add_argument("--asset-metadata", help="Optional asset catalog for target categories")
    parser.add_argument("--observation-config", help="Require rendered goal visibility with this camera configuration")
    parser.add_argument("--output", required=True, help="New output directory; existing directories are refused")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        parser.error("output directory already exists")
    config = SamplingConfig.model_validate_json(Path(args.config).read_text())
    navigation = load_sampling_inputs(args.navigation)
    observation = None
    if args.observation_config:
        path = Path(args.observation_config).resolve()
        observation = ObservationConfig.model_validate_json(path.read_text())
        if observation.agent_id != navigation["metadata"]["config"]["agent"]["id"]:
            raise ValueError("Observation agent does not match the navigation agent")
        navigation["input_sha256"][str(path)] = file_hash(path)
    catalog = None
    if args.asset_metadata:
        path = Path(args.asset_metadata).resolve()
        navigation["input_sha256"][str(path)] = file_hash(path)
        catalog = AssetCatalog.from_json(path)
    output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    runtime = output / "runtime"
    runtime.mkdir()
    sys.argv = [sys.argv[0], "--portable-root", str(runtime)]
    app = SimulationApp({
        "headless": True, "multi_gpu": False, "active_gpu": 0, "create_new_stage": False,
        "enable_crashreporter": False, "fast_shutdown": True,
        "extra_args": ["--/app/settings/persistent=false", "--/app/extensions/fsWatcherEnabled=false",
                       f"--/rtx/shaderDb/shaderCachePath={project_root / '.cache/isaac-shaders/shadercache'}",
                       f"--/rtx/shaderDb/driverShaderCachePath={project_root / '.cache/isaac-shaders/nv_shadercache'}",
                       f"--/log/file={runtime / 'sampling.log'}"],
    })
    try:
        from pxr import Usd
        from legoscene.navigation.queries import physics_queries

        if observation is not None:
            import omni.timeline
            import omni.usd

            context = omni.usd.get_context()
            if not context.open_stage(navigation["metadata"]["scene_usd"]):
                raise ValueError("Could not open navigation source USD")
            omni.timeline.get_timeline_interface().stop()
            stage = context.get_stage()
        else:
            stage = Usd.Stage.Open(navigation["metadata"]["scene_usd"])
        if not stage:
            raise ValueError("Could not open navigation source USD")
        targets, rejected = collect_targets(stage, navigation["scene"], catalog)
        print(f"[Sampling] {len(targets)} geometry targets; {len(rejected)} rejected", flush=True)
        print("[Sampling] Building VLNTube object relationships from USD surfaces...", flush=True)
        graph = build_scene_graph(stage, targets)
        goals = select_goals(targets, graph, config.seed)
        save_json(output / "scene_graph.json", graph)
        save_json(output / "goals.json", goals)
        print(f"[Sampling] {len(goals)} bidirectionally unique relationship goals; "
              f"up to {config.episodes_per_target} paths per goal, 51 attempts", flush=True)

        def progress(target, attempts, accepted, status):
            print(f"[Sampling] {target}: attempt {attempts}, accepted {accepted}, {status}", flush=True)

        agent = NavigationConfig.model_validate(navigation["metadata"]["config"])
        with physics_queries(stage, navigation["scene"], agent) as queries:
            if observation is not None:
                from legoscene.navigation.observations import goal_visibility, observation_renderer

                with observation_renderer(app, stage, observation.camera) as capture:
                    def visible(target, state):
                        frame = capture(state)
                        visibility, _ = goal_visibility(frame["segmentation"], target["prim_path"],
                                                        observation.camera.resolution, observation.goal_min_visible_pixels)
                        return visibility["target_visible"]

                    result = sample_tasks(navigation, goals, config, queries, progress=progress, goal_visible=visible)
                result["report"]["goal_observation_config"] = observation.model_dump()
                result["report"]["goal_observation_config_sha256"] = observation.identity()
            else:
                result = sample_tasks(navigation, goals, config, queries, progress=progress)
        result["report"]["rejected_targets"] = rejected
        result["report"]["geometry_target_count"] = len(targets)
        result["report"]["navigation_directory"] = str(Path(args.navigation).resolve())
        for path, checksum in navigation["input_sha256"].items():
            if file_hash(Path(path)) != checksum:
                raise ValueError(f"Input changed during task sampling: {path}")
        save_tasks(result, navigation, output)
        report = result["report"]
        print(f"[Sampling] {report['status']}: {report['accepted_episodes']}/{report['requested_episodes']} episodes → {output}", flush=True)
        if not result["episodes"]:
            raise ValueError("No tasks were generated; inspect sampling_report.json")
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            save_json(output / "failure.json", {"error": f"{type(error).__name__}: {error}"})
            print(f"[Sampling failed] {error}", file=sys.stderr, flush=True)
            os._exit(1)
        app.close()


if __name__ == "__main__":
    main()
