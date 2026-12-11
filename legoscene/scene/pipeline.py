"""Complete the MANSION-style furnishing stages from saved final floorplans."""

from __future__ import annotations

import json
import shutil
from contextvars import copy_context
from pathlib import Path

from shapely.geometry import Polygon

from ..assets.config import load_asset_catalog, load_scene_config
from ..llm import OpenAIWrapper
from ..pipeline.state import PipelineState, Resources
from ..pipeline.stages import SCENE_PROGRESS, stage_plan
from ..progress import attach_run_directory, logged_run, message, show_pipeline, step
from ..planning.room_policy import is_washroom
from ..procedural.models import ProceduralObject
from ..procedural.placement import place_objects
from ..procedural.templates import generate_objects
from .attachments import overlaps, place_wall_objects
from .common import ask_json, save_json
from .layout import navigable
from .structure import room_door_areas
from .usd import export_scene
from .vertical import build_vertical_geometry


def _prepare_stair_access(state, paths, height):
    from .vertical import plan_stair_access
    try:
        state.portable["stair_access"] = plan_stair_access({int(i): json.loads(Path(path).read_text())
            for i, path in paths.items()}, height, state.resources.scene_config.geometry)
    except ValueError as exc:
        save_json(Path(state.portable["run_dir"]) / "stairs_summary.json",
                  {"building": {"status": "error", "error": str(exc)}})
        raise


def prepare_structures(state, *, with_objects=False, with_floor=False):
    if state.resources.scene_config is None:
        raise ValueError("Scene construction requires a scene configuration")
    if state.resources.llm is None:
        state.resources.llm = OpenAIWrapper(state.config.llm_config_path)
    run_dir = Path(state.portable.get("root_run_dir") or state.portable["run_dir"])
    state.portable["run_dir"] = str(run_dir)
    state.portable["floorplan_jsons"] = {int(idx): info["floorplan_json"]
        for idx, info in state.portable.get("per_floor_results", {}).items()} or state.portable.get("floorplan_jsons", {})
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from .architecture.pipeline import run_floor
    from .architecture.adapter import to_local_scene
    retriever = None
    if with_objects:
        from .objects.pipeline import ObjectRetriever, apply_selection
        catalog = state.resources.assets
        if hasattr(catalog, "prepare_run"):
            catalog.prepare_run(run_dir)
        retriever = ObjectRetriever(catalog)
        retriever._load_encoder()

    for index, path in state.portable["floorplan_jsons"].items():
        source = Path(path)
        target = run_dir / f"floor_{index}" / "floorplan.json"
        if source.is_file() and source.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            state.portable["floorplan_jsons"][index] = str(target)
    manifest = {
        "requirement": state.portable["requirement"],
        "program_json": state.portable["program_json"],
        "run_dir": str(run_dir),
        "floorplan_jsons": state.portable["floorplan_jsons"],
        "per_floor_results": state.portable.get("per_floor_results", {}),
    }
    per_floor = {str(index): {**state.portable.get("per_floor_results", {}).get(str(index), {}),
                             "floorplan_json": path}
                 for index, path in state.portable["floorplan_jsons"].items()}
    state.portable["per_floor_results"] = per_floor
    manifest["per_floor_results"] = per_floor
    save_json(run_dir / "floorplans_manifest.json", manifest)
    if not per_floor:
        raise RuntimeError("Floorplan stage produced no per_floor_results; cannot proceed to structure stage")
    try:
        program = json.loads(Path(state.portable["program_json"]).read_text())
    except (OSError, ValueError):
        # Program annotations are optional downstream metadata, as in the
        # reference segment loader; they must not gate structure planning.
        program = {}
    scenes = []
    results = {}
    _prepare_stair_access(state, {index: info["floorplan_json"] for index, info in per_floor.items()},
                         state.config.portable_floor_height or program.get("floor_height_m", 2.7))
    with ThreadPoolExecutor(max_workers=max(1, len(per_floor))) as executor:
        options = {"with_floor": True} if with_floor else {}
        futures = {executor.submit(copy_context().run, run_floor, state, int(index), info, run_dir, retriever, **options): index
                   for index, info in per_floor.items()}
        for future in as_completed(futures):
            index = futures[future]
            try:
                native = future.result()
            except Exception as exc:
                # MANSION records a failed floor and lets the other floors finish.
                results[index] = {"status": "error", "error_type": type(exc).__name__, "error": str(exc)}
                message(f"第 {index} 层结构失败：{type(exc).__name__}: {exc}", level="ERROR", exception=exc)
                continue
            floorplan = json.loads(Path(per_floor[index]["floorplan_json"]).read_text())
            scene = to_local_scene(native, floorplan, int(index), state.resources.scene_config.geometry,
                                   state.resources.scene_config.placement)
            if with_objects:
                scene = apply_selection(scene, native, catalog)
            if with_floor:
                from .placement.pipeline import apply_floor
                scene = apply_floor(scene, native)
            floor_program = next((f for f in program.get("floors", []) if int(f["index"]) == int(index)), {})
            program_rooms = {r["id"]: r for r in floor_program.get("rooms", [])}
            for room in scene["rooms"]:
                planned = program_rooms.get(room["id"], {})
                room["program_notes"] = planned.get("notes", "")
                room["target_area_m2"] = planned.get("area_estimate")
            scenes.append(scene)
            results[index] = {"status": "ok", "structure_json": str(run_dir / f"floor_{index}/structure.json")}
            if with_objects:
                results[index]["usd_conversion_omissions"] = scene["selection_conversion_omissions"]
    scenes.sort(key=lambda scene: scene["floor_index"])
    state.portable["structure_results"] = results
    save_json(run_dir / "structure_summary.json", results)
    if with_objects:
        objects_results = {index: {**result, **({"scene_selected_json": str(
            run_dir / f"floor_{index}/scene_selected.json")} if result["status"] == "ok" else {})}
            for index, result in results.items()}
        state.portable["objects_results"] = objects_results
        save_json(run_dir / "objects_summary.json", objects_results)
    if with_floor:
        floor_results = {index: {**result, **({"scene_floor_json": str(
            run_dir / f"floor_{index}/scene_floor.json")} if result["status"] == "ok" else {})}
            for index, result in results.items()}
        state.portable["floor_results"] = floor_results
        save_json(run_dir / "floor_summary.json", floor_results)
    state.portable["scenes"] = scenes
    return state


def prepare_and_select_objects(state):
    return prepare_structures(state, with_objects=True)


def prepare_select_and_place_floor(state):
    return prepare_structures(state, with_objects=True, with_floor=True)


def _save_procedural_objects(state, objects):
    state.portable["procedural_objects"] = [item.model_dump() for item in objects]
    save_json(Path(state.portable["run_dir"]) / "procedural_objects.json", {
        "schema_version": "legoscene.procedural.v1",
        "seed": state.resources.scene_config.procedural.seed,
        "objects": state.portable["procedural_objects"],
    })


def select_scene_objects(state):
    procedural = state.resources.scene_config.procedural
    if procedural is not None:
        with step("程序化物体参数采样与生成", stage="资产选型", substage="参数采样"):
            _save_procedural_objects(state, generate_objects(procedural))
        return state
    from .objects.pipeline import select_scene_objects as select
    return select(state)


def layout_scene_objects(state):
    if state.resources.scene_config.procedural is not None:
        objects = [ProceduralObject.model_validate(item) for item in state.portable["procedural_objects"]]
        with step("程序化物体放置与几何校验", stage="家具摆放", substage="布局求解与校验"):
            placed, report = place_objects(objects, state.portable["scenes"], state.resources.scene_config.placement)
        save_json(Path(state.portable["run_dir"]) / "procedural_validation.json", report)
        if not report["passed"]:
            raise ValueError("Procedural placement failed; inspect procedural_validation.json")
        _save_procedural_objects(state, placed)
        for scene in state.portable["scenes"]:
            scene["procedural_objects"] = [item.model_dump() for item in placed if item.placement.floor == scene["floor_index"]]
            save_json(Path(state.portable["run_dir"]) / f"floor_{scene['floor_index']}/scene.json", scene)
        return state
    from .placement.pipeline import place_scene_floors
    if "floor_results" not in state.portable:
        state = place_scene_floors(state)
    settings = state.resources.scene_config.placement
    settings = settings.model_copy(update={"wall_clearance_m": settings.wall_clearance_m
        + state.resources.scene_config.geometry.wall_thickness_m / 2})
    for scene in state.portable["scenes"]:
        scene["layout_results"] = {}
        scene["wall_objects"] = []
        for room in scene["rooms"]:
            if room.get("type", "").lower() in {"stair", "elevator"}:
                continue
            objects = [item for item in scene["selected_objects"] if item["roomId"] == room["id"]]
            placements = [item for item in scene["floor_objects"] if item["roomId"] == room["id"]]
            folder = Path(state.portable["run_dir"]) / "temp" / f"floor_{scene['floor_index']}" / "wall_layout" / room["id"]
            report = {}
            wall_objects = place_wall_objects(scene, room, objects, placements, state.resources.llm,
                                              folder, settings, report=report)
            report["selected_count"] = len(objects)
            report["total_placed_count"] = len(placements) + len(wall_objects)
            scene["layout_results"][room["id"]] = report
            scene["wall_objects"].extend(wall_objects)
        scene["small_objects"] = []
        save_json(Path(state.portable["run_dir"]) / f"floor_{scene['floor_index']}/scene.json", scene)
    return state


def prepare_stairs(state):
    """The stair-only core stage, after floor and wall object placement."""
    run_dir = Path(state.portable["run_dir"])
    scenes = state.portable["scenes"]
    state.portable.pop("stairs_results", None)
    try:
        for stage in ("structure", "objects", "floor"):
            failed = [str(i) for i, r in state.portable.get(stage+"_results", {}).items() if r["status"] != "ok"]
            if failed:
                raise ValueError("Cannot prepare stairs after failed "+stage+" floors: "+", ".join(failed))
        expected = {int(i) for i in state.portable.get("floorplan_jsons", {})}
        if expected and {s["floor_index"] for s in scenes} != expected:
            raise ValueError("Cannot connect stairs with missing floor scenes")
        with step("楼梯核心处理与程序化生成", heartbeat=True, level="DEBUG"):
            build_vertical_geometry(scenes, state.resources.scene_config.geometry)
        for scene in scenes:
            cores = {r["id"] for r in scene["rooms"] if r.get("type", "").lower() == "stair"}
            for key in ("floor_objects", "wall_objects", "small_objects", "selected_objects"):
                scene[key] = [o for o in scene.get(key, []) if o["roomId"] not in cores]
            scene["selection_conversion_omissions"] = [o for o in scene.get("selection_conversion_omissions", [])
                                                        if o["room_id"] not in cores]
            for core in cores:
                scene.get("object_selection_plan", {}).pop(core, None)
            save_json(run_dir / f"floor_{scene['floor_index']}/stairs.json", {
                "schema_version": "legoscene.stairs.v1", "coordinate_system": "world_m_z_up",
                "floor_index": scene["floor_index"], "parameters": state.resources.scene_config.geometry.model_dump(),
                "parts": scene["stairs_geometry"], "validation": scene["vertical_validation"]})
            save_json(run_dir / f"floor_{scene['floor_index']}/scene.json", scene)
        state.portable["stairs_results"] = {str(s["floor_index"]): {"status": "ok", "parts": len(s["stairs_geometry"])}
                                            for s in scenes}
    except ValueError as exc:
        save_json(run_dir / "stairs_summary.json", {"building": {"status": "error", "error": str(exc)}})
        raise
    save_json(run_dir / "stairs_summary.json", state.portable["stairs_results"])
    return state


def prepare_toilet_suite(state):
    """Reserved post-processing interface; currently a no-op."""
    return state


def refine_small_objects(state):
    """Reserved small-object review interface; currently a no-op."""
    return state


def generate_small_objects(state):
    """Reserved small-object placement interface; currently a no-op."""
    return state


def validate_layout(scene, settings):
    errors = ["excluded_room:" + room["id"] for room in scene["rooms"] if is_washroom(room)]
    objects = scene["floor_objects"] + scene["wall_objects"] + scene["small_objects"]
    asset_count = len(objects)
    objects = objects + [
        {
            **part,
            "roomId": item["roomId"],
            "object_name": item["object_name"] + "/" + part["name"],
            "architecture_group": item["object_name"],
        }
        for item in scene["floor_objects"]
        for part in item.get("privacy_geometry", [])
    ]
    rooms = {room["id"]: room for room in scene["rooms"]}
    for item in objects:
        if (
            not Polygon(rooms[item["roomId"]]["vertices"], rooms[item["roomId"]].get("holes", []))
            .buffer(1e-7)
            .covers(Polygon(item["footprint_m"]))
        ):
            errors.append("out_of_room:" + item["object_name"])
        if (
            item["base_z_m"] < 0
            or item["base_z_m"] + item["dimensions_m"][2] > scene["wall_height"]
        ):
            errors.append("invalid_height:" + item["object_name"])
        if item.get("location") == "floor":
            for portal in room_door_areas(scene, item["roomId"]):
                if Polygon(item["footprint_m"]).intersection(Polygon(portal["polygon"])).area > 1e-7:
                    errors.append("door_reserve:" + item["object_name"] + ":" + portal["id"])
    for index, a in enumerate(objects):
        for b in objects[index + 1 :]:
            if (
                a["roomId"] != b["roomId"]
                or a.get("parent") == b["object_name"]
                or b.get("parent") == a["object_name"]
                or (
                    a.get("architecture_group") is not None
                    and a.get("architecture_group") == b.get("architecture_group")
                )
            ):
                continue
            if overlaps(a, b):
                errors.append("overlap:" + a["object_name"] + ":" + b["object_name"])
    for rid, room in rooms.items():
        if room.get("type", "").lower() in {"stair", "elevator"}:
            continue
        floor = [item for item in scene["floor_objects"] if item["roomId"] == rid]
        if scene.get("floor_layout_source") != "MANSION" and not navigable(
            Polygon(room["vertices"], room.get("holes", [])),
            floor,
            room_door_areas(scene, rid),
            radius=settings.robot_radius_m,
            wall_margin=scene["wall_thickness"] / 2 + settings.wall_clearance_m,
        ):
            errors.append("navigation_failed:" + rid)
    requested = {(item["roomId"], item["object_name"]) for item in scene.get("selected_objects", [])}
    requested.update((item["room_id"], item["object_name"])
                     for item in scene.get("selection_conversion_omissions", []))
    actual = {(item["roomId"], item["object_name"]) for item in objects}
    omitted = sorted(requested - actual)
    return {
        "passed": not errors,
        "errors": errors,
        "object_count": asset_count,
        "architectural_panel_count": len(objects) - asset_count,
        "scope": ("room_bounds_conservative_3d_boxes_measured_support; source_floor_navigation"
                  if scene.get("floor_layout_source") == "MANSION" else
                  "room_bounds_conservative_3d_boxes_measured_support_and_static_2d_robot_connectivity"),
        "navigation_method": ("MANSION_floor_solver_with_rank_zero_fallback"
                              if scene.get("floor_layout_source") == "MANSION" else
                              "mansion_component_fallback_static_2d; skipped when no doors"),
        "navigation_checked_by_room": {rid: scene.get("floor_layout_source") != "MANSION" and bool(room_door_areas(scene, rid)) for rid, room in rooms.items()
                                       if room.get("type", "").lower() not in {"stair", "elevator"}},
        "complete": not omitted and not errors and asset_count == len(scene.get("selected_objects", objects)),
        "omitted_requests": ["/".join(item) for item in omitted],
        "program_areas_m2": {rid: {"target_estimate": room["target_area_m2"],
                                  "actual": Polygon(room["vertices"], room.get("holes", [])).area}
                             for rid, room in rooms.items() if room.get("target_area_m2") is not None},
        "room_results": scene.get("layout_results", {}),
    }


def export_scene_node(state):
    run_dir = Path(state.portable["run_dir"])
    settings = state.resources.scene_config
    failed = [index for index, result in state.portable.get("structure_results", {}).items()
              if result["status"] == "error"]
    if failed:
        raise ValueError("Cannot export failed structure floors: " + ", ".join(failed)
                         + "; inspect structure_summary.json")
    failed_objects = [index for index, result in state.portable.get("objects_results", {}).items()
                      if result["status"] == "error"]
    if failed_objects:
        raise ValueError("Cannot export failed object-selection floors: " + ", ".join(failed_objects)
                         + "; inspect objects_summary.json")
    failed_floors = [index for index, result in state.portable.get("floor_results", {}).items()
                     if result["status"] == "error"]
    if failed_floors:
        raise ValueError("Cannot export failed floor layouts: " + ", ".join(failed_floors)
                         + "; inspect floor_summary.json")
    reports = [validate_layout(scene, settings.placement)
               for scene in state.portable["scenes"]]
    if settings.procedural is not None and not state.config.empty_building:
        for scene, report in zip(state.portable["scenes"], reports):
            report["procedural_object_count"] = len(scene.get("procedural_objects", []))
            report["robot_traversal_verified"] = False
            report["scope"] = "background_static_2d_connectivity; procedural geometry checked separately"
    save_json(run_dir / "layout_validation.json", reports)
    if not all(report["passed"] for report in reports):
        errors = [error for report in reports for error in report["errors"]]
        save_json(run_dir / "scene.validation.json", {
            "passed": False, "usd_written": False, "stage": "layout",
            "errors": errors,
            "physics_simulation_verified": False,
        })
        raise ValueError("Layout or room requirements validation failed: " + "; ".join(errors)
                         + "; inspect layout_validation.json")
    if len(state.portable["scenes"]) > 1 and "stairs_results" not in state.portable:
        raise ValueError("Run the stairs stage before USD export")
    if state.config.empty_building:
        for scene in state.portable["scenes"]:
            save_json(run_dir / f"floor_{scene['floor_index']}/scene.json", scene)
    if any(scene.get("architecture_assets_pending") for scene in state.portable["scenes"]):
        materials = None
    else:
        prompt = """Translate the room floor/wall material descriptions into an explicit untextured PBR approximation.
Return JSON {"floor":{"color":[0.5,0.4,0.3],"roughness":0.6},"wall":{"color":[0.9,0.9,0.9],"roughness":0.8},
"room_materials":{"floor_index/room_id":{"floor":{"color":[0.5,0.4,0.3],"roughness":0.6},"wall":{"color":[0.9,0.9,0.9],"roughness":0.8}}}}.
Include every exact supplied room key; preserve differences between wet rooms, offices and circulation.
Colors are linear RGB in 0..1, roughness in 0..1. Do not claim texture assets are present. Descriptions:\n"""
        room_descriptions = {
            f"{scene['floor_index']}/{room['id']}": {
                key: room.get(key) for key in ("floor_material", "wall_material")
            }
            for scene in state.portable["scenes"]
            for room in scene["rooms"]
        }
        prompt += json.dumps(room_descriptions)

        def validate(value):
            if set(value["room_materials"]) != set(room_descriptions):
                raise ValueError("Every room needs its own material parameters")
            for parameters in [value, *value["room_materials"].values()]:
                for kind in ("floor", "wall"):
                    if (
                        len(parameters[kind]["color"]) != 3
                        or any(not 0 <= v <= 1 for v in parameters[kind]["color"])
                        or not 0 <= parameters[kind]["roughness"] <= 1
                    ):
                        raise ValueError("Invalid PBR parameters")

        materials = ask_json(
            state.resources.llm, prompt, run_dir / "structural_materials.json", validate
        )
    state.portable["scene_usd"] = export_scene(
        state.portable["scenes"],
        state.resources.assets,
        settings.geometry,
        run_dir / "scene.usda",
        materials,
        lighting=settings.lighting,
        layout_reports=reports,
    )
    return state


SCENE_STAGES = [
    ("structure", prepare_structures),
    ("objects", select_scene_objects),
    ("layout", layout_scene_objects),
    ("stairs", prepare_stairs),
    ("prepare_toilet_suite", prepare_toilet_suite),
    ("refine_small_objects", refine_small_objects),
    ("generate_small_objects", generate_small_objects),
    ("usd", export_scene_node),
]


@logged_run
def resume_scene(config, run_dir, *, until="usd"):
    if config.scene_config_path is None or until not in {name for name, action in SCENE_STAGES}:
        raise ValueError("Resume requires scene_config_path and a scene-stage stop value")
    if config.empty_building and until in {"objects", "layout"}:
        raise ValueError("empty building skips objects/layout; stop at structure or usd")
    run_dir = Path(run_dir).resolve()
    attach_run_directory(run_dir)
    manifest_path = run_dir / "floorplans_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        # Standalone --until floorplan runs retain these final inputs directly.
        program = run_dir / "building_program.json"
        manifest = {"run_dir": str(run_dir), "program_json": str(program),
                    "requirement": config.portable_requirement or config.query,
                    "floorplan_jsons": {int(path.parent.name.split("_")[1]): str(path)
                                        for path in run_dir.glob("floor_*/floorplan.json")}}
        if not program.is_file() or not manifest["floorplan_jsons"]:
            raise FileNotFoundError("Resume needs building_program.json and floor_N/floorplan.json")
    for path in manifest["floorplan_jsons"].values():
        floorplan = json.loads(Path(path).read_text())
        excluded = [node["id"] for node in floorplan.get("nodes", []) if is_washroom(node)]
        if excluded:
            raise ValueError("Saved floorplan contains excluded washrooms: " + ", ".join(excluded)
                             + "; start a new run to regenerate the room program and floorplans")
    settings = load_scene_config(config.scene_config_path)
    show_pipeline(stage_plan(until, empty_building=config.empty_building,
                             procedural=settings.procedural is not None, resume=True))
    resources = Resources(
        llm=OpenAIWrapper(config.llm_config_path),
        assets=None if config.empty_building else load_asset_catalog(config.scene_config_path),
        scene_config=settings,
    )
    state = PipelineState(config, portable=manifest, resources=resources)
    program = json.loads(Path(manifest["program_json"]).read_text())
    _prepare_stair_access(state, manifest["floorplan_jsons"],
                         config.portable_floor_height or program.get("floor_height_m", 2.7))
    for name, action in SCENE_STAGES:
        if config.empty_building and name in {"objects", "layout"}:
            continue
        floors = state.portable["floorplan_jsons"]
        summary = run_dir / f"{name}_summary.json"
        cached_results = json.loads(summary.read_text()) if summary.exists() else {}
        completed = all(result.get("status") == "ok" for result in cached_results.values())
        if name == "structure" and until != "structure" and completed and all(
                (run_dir / f"floor_{index}/structure.json").is_file() for index in floors):
            from .architecture.adapter import to_local_scene
            from .architecture.door_geometry import load_scene_with_doors
            state.portable["scenes"] = [to_local_scene(
                load_scene_with_doors(run_dir / f"floor_{index}/structure.json", settings.geometry,
                                     state.portable["stair_access"].get(int(index), {}), settings.placement),
                json.loads(Path(path).read_text()), int(index), settings.geometry, settings.placement)
                for index, path in sorted(floors.items(), key=lambda pair: int(pair[0]))]
            state.portable["structure_results"] = cached_results
            message(f"复用已有结构：{len(floors)} 层")
            continue
        if name == "objects" and until in {"layout", "stairs", "usd"} and settings.procedural is None and completed and all(
                (run_dir / f"floor_{index}/scene_selected.json").is_file() for index in floors):
            from .objects.pipeline import apply_selection
            from .architecture.door_geometry import load_scene_with_doors
            if hasattr(resources.assets, "prepare_run"):
                resources.assets.prepare_run(run_dir)
            state.portable["scenes"] = [apply_selection(scene,
                load_scene_with_doors(run_dir / f"floor_{scene['floor_index']}/scene_selected.json", settings.geometry,
                                     state.portable["stair_access"].get(scene["floor_index"], {}), settings.placement),
                resources.assets) for scene in state.portable["scenes"]]
            state.portable["objects_results"] = cached_results
            message(f"复用已有资产选型：{len(floors)} 层")
            continue
        if name == "layout" and until in {"stairs", "usd"} and settings.procedural is None and all(
                (run_dir / f"floor_{index}/scene.json").is_file() for index in floors):
            summary = run_dir / "floor_summary.json"
            floor_results = json.loads(summary.read_text()) if summary.is_file() else {}
            cached = [json.loads((run_dir / f"floor_{s['floor_index']}/scene.json").read_text())
                      for s in state.portable["scenes"]]
            if (floor_results and {int(i) for i in floor_results} == {s["floor_index"] for s in cached}
                    and all(r["status"] == "ok" for r in floor_results.values()) and all(
                    old.get("floor_layout_source") == "MANSION" and all(old.get(key) == new.get(key)
                    for key in ("boundary", "walls", "doors", "wall_height", "wall_thickness", "elevation_m",
                                "floor_height_m", "selected_objects")) for old, new in zip(cached, state.portable["scenes"]))):
                state.portable["scenes"] = cached
                state.portable["floor_results"] = floor_results
                message(f"复用已有家具摆放：{len(floors)} 层")
                continue
        with step(SCENE_PROGRESS.get(name, name), heartbeat=name in SCENE_PROGRESS,
                  stage=SCENE_PROGRESS.get(name), level="INFO" if name in SCENE_PROGRESS else "DEBUG"):
            state = action(state)
        if name == until:
            break
    return state
