"""Run the original floor node and adapt its result for the local USD backend."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from langgraph.graph import StateGraph

from ...pipeline.state import GraphState
from ...progress import message, step
from ..common import save_json
from ..layout import footprint
from ..objects.metadata import catalog_database
from .floor_objects import FloorObjectGenerator


def add_floor_node(graph, state, retriever, index, root):
    llm = lambda prompt: state.resources.llm.chat([{"role": "user", "content": prompt}])
    generator = FloorObjectGenerator(retriever, llm)
    directory = root / "temp" / f"floor_{index}" / "floor_layout"
    visuals = root / f"floor_{index}" / "floor_layout"
    generator.grid_debug_dir = str(visuals)
    generator.grid_debug_steps_dir = str(visuals)

    def place_floor_objects(value):
        local = value["pipeline"]
        scene = local.scene
        from ..architecture.door_geometry import generate_door_geometry
        generate_door_geometry(scene, state.resources.scene_config.geometry,
                               state.resources.scene_config.placement)
        # Preserve the selection boundary before the original generator mutates it.
        save_json(root / f"floor_{index}" / "scene_selected.json", scene)
        directory.mkdir(parents=True, exist_ok=True)
        scene["debug_artifacts_dir"] = str(directory)
        scene["artifacts_dir"] = str(directory)
        scene.setdefault("open_walls", [])
        scene.setdefault("rooms", [])
        scene.setdefault("doors", [])
        with step(f"第 {index} 层 / place_floor_objects", heartbeat=True):
            scene["floor_objects"] = generator.generate_objects(scene, use_constraint=state.config.use_constraint)
        save_json(root / f"floor_{index}" / "scene_floor.json", scene)
        return value

    name = f"place_floor_objects_{index}"
    graph.add_node(name, place_floor_objects)
    return name


def apply_floor(scene, native):
    """Convert Unity X/Z metres and Y rotation; keep the native result intact."""
    result = copy.deepcopy(scene)
    selected = {(o["roomId"], o["object_name"]): o for o in scene["selected_objects"]}
    result["floor_objects"] = []
    for item in native["floor_objects"]:
        key = item["roomId"], item["object_name"]
        if key not in selected:
            # Mesh conversion omissions are already recorded by apply_selection.
            continue
        record = selected[key]
        center = [item["position"]["x"], item["position"]["z"]]
        yaw = (-item["rotation"]["y"]) % 360
        polygon = footprint(record["dimensions_m"], center, yaw)
        result["floor_objects"].append({
            **record, "center_xy_m": center, "yaw_deg": yaw,
            # Native centers use annotation heights; measured floor assets rest at zero.
            "base_z_m": 0.,
            "footprint_m": list(map(list, polygon.exterior.coords)),
        })
    result["floor_layout_source"] = "MANSION"
    result["raw_object_constraint_llm"] = copy.deepcopy(native.get("raw_object_constraint_llm", {}))
    return result


def place_scene_floors(state):
    root = Path(state.portable["run_dir"])
    retriever = SimpleNamespace(database=catalog_database(state.resources.assets))

    def run(scene):
        index = scene["floor_index"]
        local = copy.copy(state)
        local.scene = json.loads((root / f"floor_{index}" / "scene_selected.json").read_text())
        graph = StateGraph(GraphState)
        name = add_floor_node(graph, state, retriever, index, root)
        graph.set_entry_point(name)
        graph.set_finish_point(name)
        return graph.compile().invoke({"pipeline": local},
            config={"recursion_limit": state.config.recursion_limit})["pipeline"].scene

    scenes, results = [], {}
    with ThreadPoolExecutor(max_workers=max(1, len(state.portable["scenes"]))) as executor:
        futures = {executor.submit(run, scene): scene for scene in state.portable["scenes"]}
        for future in as_completed(futures):
            scene = futures[future]
            index = str(scene["floor_index"])
            try:
                native = future.result()
            except Exception as exc:
                results[index] = {"status": "error", "error_type": type(exc).__name__, "error": str(exc)}
                save_json(root / "temp" / f"floor_{index}" / "floor_layout" / "diagnostic.json", results[index])
                message(f"第 {index} 层地面布局失败：{exc}")
                continue
            scenes.append(apply_floor(scene, native))
            results[index] = {"status": "ok", "scene_floor_json": str(root / f"floor_{index}" / "scene_floor.json")}
    state.portable["scenes"] = sorted(scenes, key=lambda scene: scene["floor_index"])
    state.portable["floor_results"] = results
    save_json(root / "floor_summary.json", results)
    return state
