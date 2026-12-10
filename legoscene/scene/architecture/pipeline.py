"""Per-floor MANSION structure graph, ending after window planning.

Only resource loading and output locations are local adapters. The graph has
the same nodes and edges as the reference placement graph through windows.
"""

import copy
import json
import random
import traceback
from pathlib import Path

from langgraph.graph import StateGraph

from ...pipeline.io import save_scene_snapshot
from ...pipeline.state import GraphState
from ...progress import step, debug_print as print
from ..common import save_json
from .context import portable_load_segment_context
from .resources import Architecture
from .rooms import generaterooms, portable_compress_geometry, generatewalls
from .topology import portable_topology_from_floorplan


def bootstrap_resources(state):
    state.resources.mansion = Architecture(
        lambda prompt: state.resources.llm.chat([{"role": "user", "content": prompt}])
    )
    return state


def init_empty_scene(state):
    mansion = state.resources.mansion
    state.scene = mansion.empty_house(mansion.get_empty_scene())
    state.scene["query"] = state.config.query.replace("_", " ")
    save_scene_snapshot(state.scene, state.artifacts_dir, "00_init")
    return state


def generate_doors(state):
    if state.config.random_seed is not None:
        random.seed(state.config.random_seed)
    fp_path = state.portable.get("floorplan_json")
    if fp_path and Path(fp_path).exists():
        # Same optional original-floorplan injection as the reference node.
        try:
            state.scene["original_floorplan"] = json.loads(Path(fp_path).read_text())
        except (OSError, ValueError) as exc:
            print(f"[generate_doors] Failed to load floorplan: {exc}")
    mansion = state.resources.mansion
    state.scene = mansion.generate_doors(state.scene, mansion.additional_requirements_door)
    state.scene["stair_access"] = state.portable.get("stair_access", {}).get(state.portable["current_floor"], {})
    from .door_geometry import generate_door_geometry
    generate_door_geometry(state.scene, state.resources.scene_config.geometry,
                           state.resources.scene_config.placement)
    save_scene_snapshot(state.scene, state.artifacts_dir, "03_doors")
    raw = state.scene.get("raw_doorway_plan")
    if isinstance(raw, str):
        (Path(state.artifacts_dir) / "raw_doorway_plan.txt").write_text(raw)
    return state


def generate_windows(state):
    if state.config.random_seed is not None:
        random.seed(state.config.random_seed)
    mansion = state.resources.mansion
    state.scene = mansion.generate_windows(state.scene, mansion.additional_requirements_window)
    save_scene_snapshot(state.scene, state.artifacts_dir, "04_windows")
    raw = state.scene.get("raw_window_plan")
    if isinstance(raw, str):
        (Path(state.artifacts_dir) / "raw_window_plan.txt").write_text(raw)
    save_json(Path(state.portable["root_run_dir"]) / f"floor_{state.portable['current_floor']}/structure.json",
              state.scene)
    return state


def build_structure_graph(index, floor_info, root, selection_graph=None):
    graph = StateGraph(GraphState)

    def prepare(state):
        ps = state["pipeline"]
        work = root / "temp" / f"floor_{index}"
        scenes = work / "scenes"
        scenes.mkdir(parents=True, exist_ok=True)
        ps.portable.update(run_dir=str(work), current_floor=index,
                           floorplan_json=floor_info["floorplan_json"])
        ps.artifacts_dir = str(scenes)
        topo = floor_info.get("topology_json") or (ps.portable.get("topology_jsons") or {}).get(index)
        if topo:
            ps.portable["topology_json"] = topo
        return {"pipeline": ps}

    def wrap(action):
        def run(state):
            ps = state["pipeline"]
            labels = {"generatewalls": "墙体", "generate_doors": "门洞", "generate_windows": "窗户"}
            with step(labels.get(action.__name__, action.__name__), floor=index,
                      stage="结构生成", substage=labels.get(action.__name__),
                      level="INFO" if action.__name__ in labels else "DEBUG"):
                ps.portable.setdefault("structure_node_trace", []).append(action.__name__)
                return {"pipeline": action(ps)}
        return run

    stages = [
        ("bootstrap_resources", wrap(bootstrap_resources)),
        (f"prepare_existing_floor_{index}", prepare),
        (f"init_scene_{index}", wrap(init_empty_scene)),
        (f"load_segment_{index}", wrap(portable_load_segment_context)),
        (f"topo_from_fp_{index}", wrap(portable_topology_from_floorplan)),
        (f"generaterooms_{index}", wrap(generaterooms)),
        (f"compress_geometry_{index}", wrap(portable_compress_geometry)),
        (f"generatewalls_{index}", wrap(generatewalls)),
        (f"generate_doors_{index}", wrap(generate_doors)),
        (f"generate_windows_{index}", wrap(generate_windows)),
    ]
    for name, action in stages:
        graph.add_node(name, action)
    for (previous, _), (current, _) in zip(stages, stages[1:]):
        graph.add_edge(previous, current)
    graph.set_entry_point(stages[0][0])
    if selection_graph is None:
        graph.set_finish_point(stages[-1][0])
    else:
        for name, spec in selection_graph.nodes.items():
            graph.add_node(name, spec.runnable)
        graph.add_edge(stages[-1][0], f"select_objects_{index}")
        for previous, current in selection_graph.edges:
            if previous != "__start__" and current != "__end__":
                graph.add_edge(previous, current)
        final = f"place_floor_objects_{index}" if f"place_floor_objects_{index}" in selection_graph.nodes else f"refine_objects_{index}"
        graph.set_finish_point(final)
    return graph


def run_floor(state, index, floor_info, root, retriever=None, *, with_floor=False):
    local = copy.copy(state)
    local.config = copy.deepcopy(state.config)
    local.resources = copy.copy(state.resources)
    local.portable = copy.deepcopy(state.portable)
    local.portable["root_run_dir"] = str(root)
    local.scene = {}
    selection_graph = None
    if retriever is not None:
        from ..objects.pipeline import make_selection_graph
        directory = root / "temp" / f"floor_{index}" / "objects"
        directory.mkdir(parents=True, exist_ok=True)
        selection_graph = make_selection_graph(state, retriever, index, directory)
        if with_floor:
            from ..placement.pipeline import add_floor_node
            name = add_floor_node(selection_graph, state, retriever, index, root)
            selection_graph.edges.discard((f"refine_objects_{index}", "__end__"))
            selection_graph.add_edge(f"refine_objects_{index}", name)
            selection_graph.set_finish_point(name)
    graph = build_structure_graph(index, floor_info, root, selection_graph)
    try:
        with step("楼层处理", floor=index, heartbeat=True, stage="楼层处理", level="DEBUG") as task:
            result = graph.compile().invoke({"pipeline": local},
                config={"recursion_limit": local.config.recursion_limit})["pipeline"]
            task.result(f"房间 {len(result.scene['rooms'])} 个，门洞 {len(result.scene.get('doors', []))} 个")
    except Exception as exc:
        save_json(root / "temp" / f"floor_{index}" / "diagnostic.json", {
            "floor_id": index, "status": "error", "error_type": type(exc).__name__,
            "error": str(exc), "traceback": traceback.format_exc(),
            "node_trace": local.portable.get("structure_node_trace", []),
        })
        raise
    if retriever is not None and not with_floor:
        save_json(root / f"floor_{index}/scene_selected.json", result.scene)
    save_json(root / "temp" / f"floor_{index}" / "structure_node_trace.json",
              result.portable["structure_node_trace"])
    return result.scene
