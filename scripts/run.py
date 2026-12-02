"""Run the implemented building-generation stages with MANSION-style inputs."""

import argparse
import os

from legoscene.pipeline.graph import run_pipeline
from legoscene.pipeline.state import make_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-config", default="config/llm.json", help="LLM JSON configuration (relative to project root)")
    parser.add_argument("--scene-config", help="Scene JSON configuration (paths, asset metadata)")
    parser.add_argument("--empty-building", action="store_true", help="Build architecture without furniture or an asset catalog")
    parser.add_argument("--until", choices=["outline","program","topology","cuts","floorplan","structure","objects","layout","stairs","usd"])
    parser.add_argument("--resume", help="Resume scene construction from a saved run's floorplans_manifest.json")
    args = parser.parse_args()
    if args.empty_building and (not args.scene_config or args.until in {"objects", "layout"}):
        parser.error("--empty-building requires --scene-config and cannot stop at objects/layout")
    options = dict(
        requirement="2-story small office building with public restrooms, open office area, and conference room",
        floors=2,
        area=200,
        output_dir="llm_planning_output",
        llm_config_path=args.llm_config,
        scene_config_path=args.scene_config,
        empty_building=args.empty_building,
        # portable_outline_json_path="path/to/floor_polygon.json",
    )
    if args.scene_config:
        from legoscene.assets.config import load_scene_config
        building=load_scene_config(args.scene_config).building
        if building is not None:
            options.update(requirement=building.requirement,floors=building.floors,area=building.area_m2,
                           output_dir=building.output_dir,portable_outline_seed=building.outline_seed)
    cfg=make_config(**options)

    until=args.until or ("usd" if args.scene_config else "floorplan")
    if args.resume:
        if not args.scene_config or until not in {"structure","objects","layout","stairs","usd"}:
            parser.error("--resume requires --scene-config and a scene stage (--until structure/objects/layout/stairs/usd)")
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
        print(f"[LegoScene] USD scene: {state.portable['scene_usd']}")


if __name__ == "__main__":
    main()
