"""Optional XYZ navigation stages for supported surfaces and Go2 physics."""
import argparse
import json
from pathlib import Path
import re

from ..locomotion.paths import resolve_locomotion
from .io import file_hash, read


DEFAULT_MAP = Path(__file__).resolve().parents[3] / "config/navigation.spatial.xyz.scene02.unified.json"


def build_map(args):
    from ..config import NavigationConfig
    from .pipeline import configured_path
    from .surface_pipeline import build_surface

    config_path = Path(args.config).resolve()
    config = read(config_path)
    if config.get("schema_version") != "legoscene.navigation_config.3d.surface.v1":
        original = NavigationConfig.model_validate(config)
        if not args.scene or not args.usd:
            raise ValueError("The original agent configuration requires --scene and --usd")
        default = read(DEFAULT_MAP)
        profile = resolve_locomotion(default["locomotion"], DEFAULT_MAP)
        config = {
            "planning": {**default["planning"], "spacing_m": original.navigation.resolution_m,
                         "passage_execution_config": str(DEFAULT_MAP.parent / default["planning"]["passage_execution_config"])},
            "walkable_prim_patterns": default["walkable_prim_patterns"],
            "locomotion": {name: profile[name] for name in
                           ("python", "isaaclab_root", "bench_root", "policy", "action_clip", "robot_usd")},
        }
    if args.scene:
        paths = [Path(name).resolve() for name in args.scene]
        floors = [read(path) for path in paths]
        config["semantic_scene_files"] = [str(path) for path in paths]
        config["levels"] = [{"floor_index": floor["floor_index"], "ground_elevation_m": floor["elevation_m"]}
                            for floor in floors]
    if args.usd:
        scene = Path(args.usd).resolve()
        config["scene_usd"] = str(scene)
        config["scene_id"] = re.sub(r"[^A-Za-z0-9_-]+", "_", scene.parent.name).strip("_-") or "scene"
        config.pop("semantic_assets", None)
    if getattr(args, "scene_id", None):
        config["scene_id"] = args.scene_id
    if args.asset_metadata:
        config["semantic_assets"] = str(Path(args.asset_metadata).resolve())
    scene_files = [configured_path(config_path, name) for name in config.get("semantic_scene_files", [])]
    scene_hashes = {path: file_hash(path) for path in scene_files}
    result = build_surface(config_path, Path(args.output).resolve(), config)
    if any(file_hash(path) != digest for path, digest in scene_hashes.items()):
        raise ValueError("Floor scene metadata changed while building the map")
    return result


def _export(args, parser):
    """Dispatch by declared format before validation. Never retry a failed check as 2-D."""
    if args.verify:
        if args.source or args.output or args.scene_splits:
            parser.error("--verify cannot be combined with export arguments")
        from .dataset import SCHEMA as spatial_schema

        paths = [Path(args.verify) / "metadata.json"]
        legacy_schema = "legoscene.vln_dataset.v1"
    else:
        if not args.source or not args.output:
            parser.error("Export requires --source and --output")
        from .pipeline import TASK_SCHEMA as spatial_schema

        paths = [Path(tasks) / "sampling_report.json" for tasks, _, _ in args.source]
        legacy_schema = "legoscene.navigation_tasks.v2"

    versions = set()
    for path in paths:
        manifest = read(path)
        if not isinstance(manifest, dict) or manifest.get("schema_version") not in (spatial_schema, legacy_schema):
            parser.error(f"Missing or unsupported schema_version in {path}")
        versions.add(manifest["schema_version"])
    if len(versions) != 1:
        parser.error("Cannot combine 2-D and 3-D navigation sources in one export")
    if legacy_schema in versions:
        if args.spatial:
            parser.error("--spatial requires 3-D navigation data")
        from .. import dataset
    else:
        from . import dataset

    if args.verify:
        return dataset.validate_dataset(args.verify)
    splits = read(args.scene_splits) if args.scene_splits else None
    result = dataset.export_dataset(args.source, args.output, splits=splits)
    if legacy_schema in versions:
        # Avoid printing the legacy provenance tables and per-agent configurations.
        return {key: result[key] for key in ("schema_version", "status", "episode_count", "frame_count", "scene_count")}
    return result


def main(stage):
    parser = argparse.ArgumentParser(description=f"LegoScene 3-D navigation: {stage}")
    # Old commands using this flag still run the same stages.
    parser.add_argument("--spatial", action="store_true", help=argparse.SUPPRESS)
    if stage == "build":
        parser.add_argument("--scene", action="append", help="Original floor scene JSON; repeat for each floor")
        parser.add_argument("--usd", help="Composed building USD")
        parser.add_argument("--asset-metadata", help="Original asset catalog")
        parser.add_argument("--config", default=str(DEFAULT_MAP))
        parser.add_argument("--output", required=True)
    elif stage == "sample":
        parser.add_argument("--navigation", required=True)
        parser.add_argument("--config", help="XYZ support/object sampling options or fixed_tasks")
        parser.add_argument("--passage-navigation", help="Optional second map for legacy two-map runs")
        parser.add_argument("--per-task", type=int, help="Sample this many of each kind on one unified XYZ map")
        parser.add_argument("--seed", type=int, help="Random seed for the four-task suite")
        parser.add_argument("--asset-metadata")
        parser.add_argument("--observation-config", help="Require target visibility in the terminal RGB-D frame")
        parser.add_argument("--start", nargs=3, type=float, metavar=("X", "Y", "Z"))
        parser.add_argument("--goal", nargs=3, type=float, metavar=("X", "Y", "Z"))
        parser.add_argument("--instruction")
        parser.add_argument("--output", required=True)
    elif stage == "observe":
        parser.add_argument("--tasks", required=True)
        parser.add_argument("--config", help="Verify the goal observation configuration used at sampling")
        parser.add_argument("--output", required=True)
        parser.add_argument("--episode-id", action="append")
        parser.add_argument("--gpu", type=int, default=0)
        parser.add_argument("--headless", action="store_true", default=True)
        parser.add_argument("--gui", action="store_true")
        parser.add_argument("--retry-ascent", action="store_true",
                            help="Use the next recovery seed for one stalled ascent")
        parser.add_argument("--skip-failed", action="store_true", help="Skip failed physical rollouts")
    elif stage == "instruct":
        parser.add_argument("--tasks", required=True)
        parser.add_argument("--observations", required=True)
        parser.add_argument("--output", required=True)
        parser.add_argument("--language", choices=("zh", "en"), default="en")
    elif stage == "export":
        parser.add_argument("--source", action="append", nargs=3, metavar=("TASKS", "OBSERVATIONS", "INSTRUCTIONS"))
        parser.add_argument("--output")
        parser.add_argument("--scene-splits")
        parser.add_argument("--verify", help="Validate a portable 2-D or 3-D dataset from its metadata")
    args = parser.parse_args()
    if stage == "build":
        result = build_map(args)
    elif stage == "sample":
        from .pipeline import load_map
        from .surface_pipeline import PLANNER, sample_surface
        if args.passage_navigation or args.per_task is not None:
            from .map_sampling import sample_profiles
            if any(v is not None for v in (args.config, args.asset_metadata, args.observation_config,
                                            args.start, args.goal, args.instruction)):
                parser.error("The four-task suite selects its own endpoints and sampling settings")
            result = sample_profiles(args.navigation, args.passage_navigation, args.output,
                                     1 if args.per_task is None else args.per_task,
                                     1025 if args.seed is None else args.seed)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return
        if args.seed is not None:
            parser.error("Use --seed with --per-task, or set seed in --config")
        base, nav = load_map(args.navigation)
        if nav.get("planner") != PLANNER:
            parser.error("Build a supported XYZ map with build_navigation3d.py before sampling")
        fixed = None
        if any(value is not None for value in (args.start, args.goal, args.instruction)):
            auto_text = args.config and read(args.config).get("collection_profile") == "journey"
            if args.start is None or args.goal is None or (args.instruction is None and not auto_text):
                parser.error("Provide --start and --goal. Supply --instruction unless using the journey profile.")
            fixed = {"start_position_m": args.start, "goal_position_m": args.goal, "instruction": args.instruction}
        result = sample_surface(base, nav, args.output, args.config, fixed_task=fixed,
                                assets_file=args.asset_metadata, observation_config=args.observation_config)
    elif stage == "observe":
        if Path(args.output).exists():
            parser.error("output directory already exists")
        if args.config:
            from ..config import ObservationConfig
            settings = ObservationConfig.model_validate(read(args.config)).model_dump(mode="json")
            report = read(Path(args.tasks) / "sampling_report.json")
            if settings != report.get("goal_observation_config"):
                parser.error("Use the same --observation-config at sampling and --config at collection")
        from .physics import collect
        result = collect(args.tasks, args.output, episode_ids=args.episode_id, headless=not args.gui,
                         gpu=args.gpu, skip_failed=args.skip_failed, retry_ascent=args.retry_ascent)
    elif stage == "instruct":
        from .pipeline import instructions
        result = instructions(args.tasks, args.observations, args.output, args.language)
    elif stage == "export":
        result = _export(args, parser)
    omitted = {"input_sha256", "output_sha256", "files_sha256", "episodes", "target_results", "rejected_targets"}
    print(json.dumps({key: value for key, value in result.items() if key not in omitted},
                     indent=2, ensure_ascii=False), flush=True)
