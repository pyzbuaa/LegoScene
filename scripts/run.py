"""Run the implemented building-generation stages with MANSION-style inputs."""

import argparse
import os
from pathlib import Path

from legoscene.pipeline.graph import run_pipeline
from legoscene.pipeline.state import make_config
from legoscene.progress import debug_print as print, log_run, message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-config", default="config/llm.json", help="LLM JSON configuration (relative to project root)")
    parser.add_argument("--scene-config", help="Scene JSON configuration (paths, asset metadata)")
    parser.add_argument("--empty-building", action="store_true", help="Build architecture without furniture or an asset catalog")
    parser.add_argument("--until", choices=["outline","program","topology","cuts","floorplan","structure","objects","layout","stairs","usd"])
    parser.add_argument("--resume", help="Resume scene construction from a saved run's floorplans_manifest.json")
    parser.add_argument("--log-level", type=str.upper, choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        default="INFO", help="Terminal detail level; full diagnostics always go to run.log")
    args = parser.parse_args()
    if args.empty_building and (not args.scene_config or args.until in {"objects", "layout"}):
        parser.error("--empty-building requires --scene-config and cannot stop at objects/layout")
    until = args.until or ("usd" if args.scene_config else "floorplan")
    if args.resume and (not args.scene_config or until not in {"structure", "objects", "layout", "stairs", "usd"}):
        parser.error("--resume requires --scene-config and a scene stage (--until structure/objects/layout/stairs/usd)")
    with log_run(args.log_level, fallback_dir="llm_planning_output") as logs:
        try:
            return execute(args, logs)
        except Exception as exc:
            message(f"运行失败：{type(exc).__name__}: {exc}", level="ERROR", exception=exc)
            return 1


def execute(args, logs):
    options = dict(
        requirement="2-story small office building with public restrooms, open office area, and conference room",
        floors=2,
        area=200,
        output_dir="llm_planning_output",
        llm_config_path=args.llm_config,
        scene_config_path=args.scene_config,
        empty_building=args.empty_building,
        log_level=args.log_level,
        # portable_outline_json_path="path/to/floor_polygon.json",
    )
    if args.scene_config:
        from legoscene.assets.config import load_scene_config
        building=load_scene_config(args.scene_config).building
        if building is not None:
            options.update(requirement=building.requirement,floors=building.floors,area=building.area_m2,
                           output_dir=building.output_dir,portable_outline_seed=building.outline_seed)
    cfg=make_config(**options)
    logs.fallback_dir = Path(cfg.portable_output_dir)

    until=args.until or ("usd" if args.scene_config else "floorplan")
    if args.resume:
        from legoscene.scene.pipeline import resume_scene
        state=resume_scene(cfg,args.resume,until=until)
    else:
        state = run_pipeline(cfg,run_name_override=os.getenv("PORTABLE_RUN_NAME"),until=until)
    if state.portable.get("layout_json"):
        print(f"[LegoScene] Outline JSON: {state.portable['layout_json']}")
        print(f"[LegoScene] Outline PNG: {state.portable['layout_png']}")
    if state.portable.get("program_json"):
        print(f"[LegoScene] Building program: {state.portable['program_json']}")
    for floor, path in sorted(state.portable.get("topology_jsons", {}).items()):
        print(f"[LegoScene] Floor {floor} topology: {path}")
    for floor, path in sorted(state.portable.get("cut_plan_jsons", {}).items()):
        print(f"[LegoScene] Floor {floor} cut plan: {path}")
    for floor, info in sorted(state.portable.get("per_floor_results", {}).items(), key=lambda item: int(item[0])):
        print(f"[LegoScene] Floor {floor} floorplan: {info['floorplan_json']}")
        if info.get("final_png"):
            print(f"[LegoScene] Floor {floor} geometry preview: {info['final_png']}")
    if state.portable.get("scene_usd"):
        message(f"USD 场景：{state.portable['scene_usd']}")
    failed = [f"F{index}/{stage}" for stage in ("structure", "objects", "floor", "stairs")
              for index, result in state.portable.get(stage + "_results", {}).items()
              if result.get("status") == "error"]
    if failed:
        raise RuntimeError("阶段失败：" + ", ".join(failed))
    message(f"运行完成，停止阶段：{until}"
            + (f"；输出：{state.portable.get('output_run_dir') or state.portable['run_dir']}"
               if state.portable.get("output_run_dir") or state.portable.get("run_dir") else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
