"""The original select_objects -> refine_objects nodes on saved structures."""

import copy
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from langgraph.graph import StateGraph

from ...pipeline.state import GraphState
from ...progress import message, step, warning
from ..common import save_json
from .metadata import exclude_toilets
from .selection import ObjectSelector
from .refinement import ObjectRefiner
from .retrieval import ObjectRetriever


def build_selection_graph(selector, refiner, index, directory):
    def select_objects(state):
        scene = state["pipeline"].scene
        for door in scene["doors"]:
            door.setdefault("doorBoxes", [])
        for window in scene["windows"]:
            window.setdefault("windowBoxes", [])
        scene["debug_artifacts_dir"] = str(directory)
        scene["artifacts_dir"] = str(directory)
        plan, selected = selector.select_objects(scene, "N/A")
        scene["object_selection_plan"] = plan
        scene["selected_objects"] = selected
        exclude_toilets(scene, getattr(selector, "database", {}))
        save_json(directory / "scene_05_select_objects.json", scene)
        return state

    def refine_objects(state):
        scene = state["pipeline"].scene
        scene["debug_dir"] = str(directory)
        state["pipeline"].scene = refiner.refine_objects(
            scene, scene["object_selection_plan"], scene["selected_objects"], "N/A")
        exclude_toilets(state["pipeline"].scene, getattr(refiner, "database", {}))
        save_json(directory / "scene_05b_refine_objects.json", state["pipeline"].scene)
        return state

    def wrap(action):
        def run(state):
            label = "规划检索" if action.__name__ == "select_objects" else "审核"
            with step(label, floor=index, heartbeat=True, stage="资产选型", substage=label) as task:
                result = action(state)
                selected = result["pipeline"].scene["selected_objects"]
                count = sum(len(items) for locations in selected.values() for items in locations.values())
                task.result(f"房间 {len(selected)} 个，选中 {count} 件物体")
                return result
        return run

    graph = StateGraph(GraphState)
    select, refine = f"select_objects_{index}", f"refine_objects_{index}"
    graph.add_node(select, wrap(select_objects))
    graph.add_node(refine, wrap(refine_objects))
    graph.set_entry_point(select)
    graph.add_edge(select, refine)
    graph.set_finish_point(refine)
    return graph


def make_selection_graph(state, retriever, index, directory):
    llm = lambda prompt: state.resources.llm.chat([{"role": "user", "content": prompt}])
    selector = ObjectSelector(retriever, llm)
    selector.used_assets = list(state.config.used_assets)
    selector.random_selection = state.config.random_selection
    refiner = ObjectRefiner(retriever.database, llm, retriever)
    original_plan = selector.plan_room
    original_refine = refiner._refine_room
    original_recover = refiner._fallback_recover
    completed = 0

    def plan_room(args):
        nonlocal completed
        with step("房间选型", floor=index, room=args[0], heartbeat=True,
                  stage="资产选型", substage="规划检索") as task:
            result = original_plan(args)
            completed += 1
            count = sum(len(result[1][kind]) for kind in ("floor", "wall"))
            task.result(f"房间 {completed}/{len(args[1]['rooms'])}，选中 {count} 件物体")
            if not count:
                message("本房间未选中物体，详见 run.log", level="DEBUG")
            return result

    def refine_room(room_id, *args, **kwargs):
        with step("房间审核", floor=index, room=room_id, heartbeat=True,
                  stage="资产选型", substage="审核") as task:
            result = original_refine(room_id, *args, **kwargs)
            task.result(f"保留 {len(result['plan'])} 类，淘汰 {len(result['discarded'])} 类")
            if result["discarded"]:
                warning(f"淘汰 {len(result['discarded'])} 类物体，候选及原因见 run.log")
            return result

    def recover_room(room_id, *args, **kwargs):
        with step("审核补救", floor=index, room=room_id, heartbeat=True,
                  stage="资产选型", substage="补救") as task:
            result = original_recover(room_id, *args, **kwargs)
            task.result(f"恢复 {len(result['plan']) if result else 0} 类物体")
            return result

    selector.plan_room = plan_room
    refiner._refine_room = refine_room
    refiner._fallback_recover = recover_room
    return build_selection_graph(selector, refiner, index, directory)


def run_floor(state, local_scene, retriever):
    index = local_scene["floor_index"]
    root = Path(state.portable["run_dir"])
    directory = root / "temp" / f"floor_{index}" / "objects"
    directory.mkdir(parents=True, exist_ok=True)
    local = copy.copy(state)
    from ..architecture.door_geometry import load_scene_with_doors
    local.scene = load_scene_with_doors(root / f"floor_{index}" / "structure.json",
                                       state.resources.scene_config.geometry,
                                       state.portable.get("stair_access", {}).get(index),
                                       state.resources.scene_config.placement)
    graph = make_selection_graph(state, retriever, index, directory)
    result = graph.compile().invoke({"pipeline": local},
        config={"recursion_limit": state.config.recursion_limit})["pipeline"].scene
    save_json(root / f"floor_{index}" / "scene_selected.json", result)
    return result


def apply_selection(scene, native, catalog):
    """Adapt final IDs to existing measured-USD layout records, after selection."""
    native = exclude_toilets(copy.deepcopy(native),
        getattr(catalog, "annotations", getattr(catalog, "records", {})))
    result = copy.deepcopy(scene)
    result["object_selection_plan"] = copy.deepcopy(native["object_selection_plan"])
    result["selected_objects"] = []
    omitted = []
    for room_id, locations in native["selected_objects"].items():
        for location, entries in locations.items():
            for name, uid, *_ in entries:
                try:
                    record = catalog.prepare_asset(uid) if hasattr(catalog, "prepare_asset") else catalog.get(uid)
                except (OSError, ValueError, KeyError) as exc:
                    omitted.append({"room_id": room_id, "object_name": name, "asset_id": uid, "error": str(exc)})
                    continue
                plan = native["object_selection_plan"][room_id].get(name.rsplit("-", 1)[0], {})
                result["selected_objects"].append({
                    "object_name": name, "assetId": uid, "roomId": room_id,
                    "location": location, "dimensions_m": list(record.dimensions_m),
                    "front_axis": record.placement_metadata.functional_front_axis,
                    "placement_type": plan.get("placement_type", "single"),
                    "objects_on_top": copy.deepcopy(plan.get("objects_on_top", [])),
                })
    result["selection_conversion_omissions"] = omitted
    return result


def select_scene_objects(state):
    catalog = state.resources.assets
    if catalog is None:
        raise ValueError("MANSION object selection requires an asset catalog")
    if hasattr(catalog, "prepare_run"):
        catalog.prepare_run(state.portable["run_dir"])
    retriever = ObjectRetriever(catalog)
    retriever._load_encoder()
    scenes, results = [], {}
    with ThreadPoolExecutor(max_workers=max(1, len(state.portable["scenes"]))) as executor:
        futures = {executor.submit(copy_context().run, run_floor, state, scene, retriever): scene
                   for scene in state.portable["scenes"]}
        for future in as_completed(futures):
            scene = futures[future]
            index = str(scene["floor_index"])
            try:
                native = future.result()
            except Exception as exc:
                results[index] = {"status": "error", "error_type": type(exc).__name__, "error": str(exc)}
                save_json(Path(state.portable["run_dir"]) / "temp" / f"floor_{index}" / "objects/diagnostic.json", results[index])
                message(f"第 {index} 层物体选择失败：{exc}", level="ERROR", exception=exc)
                continue
            adapted = apply_selection(scene, native, catalog)
            scenes.append(adapted)
            results[index] = {"status": "ok", "scene_selected_json": str(
                Path(state.portable["run_dir"]) / f"floor_{index}" / "scene_selected.json"),
                "usd_conversion_omissions": adapted["selection_conversion_omissions"]}
    state.portable["scenes"] = sorted(scenes, key=lambda scene: scene["floor_index"])
    state.portable["objects_results"] = results
    save_json(Path(state.portable["run_dir"]) / "objects_summary.json", results)
    return state
