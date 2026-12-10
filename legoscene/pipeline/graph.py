"""Run MANSION's floorplan graph, followed by the local scene adapter."""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from ..progress import logged_run, show_pipeline, step
from . import nodes
from .geometry import (
    _wrap_prepare_floor, _wrap_finalize_floor, _wrap_finalize_copy_floor,
    _wrap_floor_router, _wrap_passthrough, portable_llm_growth,
)
from ..layout.floorplan import portable_build_floorplan
from .state import GraphState, PipelineConfig, PipelineState
from .stages import NODE_PROGRESS, stage_plan
from .io import publish_floorplan_outputs


LABELS = {
    "bootstrap_resources": "初始化运行资源",
    "set_global_env_profile": "统一环境参数",
    "portable_setup_run_from_data": "运行初始化",
    "portable_generate_outline": "建筑外轮廓",
    "portable_program_and_cores": "建筑规划（功能 → 材质 → 核心区域）",
    "portable_generate_topology": "各层拓扑规划",
    "portable_plan_cut_sequence_per_floor": "各层切分顺序",
    "portable_llm_growth": "房间几何生长",
    "portable_build_floorplan": "汇总 floorplan.json",
    "stairs": "楼梯核心处理与程序化生成",
    "prepare_toilet_suite": "卫生间套件处理（空接口）",
    "refine_small_objects": "小物体审核（空接口）",
    "generate_small_objects": "小物体生成（空接口）",
}

SCENE_LABELS = {
    "prepare_structures": "结构生成", "prepare_and_select_objects": "结构与资产选型",
    "prepare_select_and_place_floor": "结构、选型与家具摆放",
    "select_scene_objects": "资产选型", "layout_scene_objects": "家具摆放",
    "prepare_stairs": "楼梯生成", "export_scene_node": "USD 导出",
}


def _bootstrap_resources(state):
    state.resources.llm = nodes.OpenAIWrapper(state.config.llm_config_path)
    return state


def _scene_node(action, *, publish=False):
    def run(state):
        if publish:
            publish_floorplan_outputs(state["pipeline"])
        label = SCENE_LABELS.get(action.__name__)
        if label:
            combined = action.__name__ in {"prepare_and_select_objects", "prepare_select_and_place_floor"}
            label = "楼层处理" if combined else label
            with step(label, heartbeat=True, stage=label, level="DEBUG" if combined else "INFO"):
                return {"pipeline": action(state["pipeline"])}
        return {"pipeline": action(state["pipeline"])}
    return run


def _wrap_node(stage):
    action = {"bootstrap_resources": _bootstrap_resources,
              "portable_llm_growth": portable_llm_growth,
              "portable_build_floorplan": portable_build_floorplan}.get(stage)
    if action is None:
        action = getattr(nodes, stage)

    def run(state):
        level = "DEBUG" if stage == "bootstrap_resources" else "INFO"
        primary, secondary = NODE_PROGRESS[stage]
        with step(LABELS[stage], level=level, heartbeat=True, stage=primary, substage=secondary):
            return {"pipeline": action(state["pipeline"])}
    return run


def _wrap_set_global_env_profile():
    return _scene_node(nodes.set_global_env_profile)


def _build_floorplan_graph(cfg: PipelineConfig) -> StateGraph:
    graph = StateGraph(GraphState)
    prefix = [
        "bootstrap_resources",
        "set_global_env_profile",
        "portable_setup_run_from_data",
        "portable_generate_outline",
        "portable_program_and_cores",
        "portable_generate_topology",
        "portable_plan_cut_sequence_per_floor",
    ]
    for stage in prefix:
        if stage == "set_global_env_profile":
            graph.add_node(stage, _wrap_set_global_env_profile())
        else:
            graph.add_node(stage, _wrap_node(stage))

    graph.set_entry_point(prefix[0])
    for prev, nxt in zip(prefix, prefix[1:]):
        graph.add_edge(prev, nxt)

    floor_ids = list(range(1, int(cfg.portable_floors) + 1))
    prev_end = "portable_plan_cut_sequence_per_floor"
    router = _wrap_floor_router()
    stage2_node = _wrap_node("portable_llm_growth")
    floorplan_node = _wrap_node("portable_build_floorplan")

    for fid in floor_ids:
        prep_name = f"prepare_floor_{fid}"
        stage2_name = f"stage2_growth_{fid}"
        fp_name = f"build_floorplan_{fid}"
        finalize_name = f"finalize_floor_{fid}"
        finalize_copy_name = f"finalize_copy_floor_{fid}"
        end_name = f"after_floor_{fid}"

        graph.add_node(prep_name, _wrap_prepare_floor(fid))
        graph.add_node(stage2_name, stage2_node)
        graph.add_node(fp_name, floorplan_node)
        graph.add_node(finalize_name, _wrap_finalize_floor(fid))
        graph.add_node(finalize_copy_name, _wrap_finalize_copy_floor(fid))
        graph.add_node(end_name, _wrap_passthrough(end_name))

        graph.add_edge(prev_end, prep_name)
        graph.add_conditional_edges(
            prep_name,
            router,
            {
                "copy": finalize_copy_name,
                "run": stage2_name,
            },
        )
        graph.add_edge(stage2_name, fp_name)
        graph.add_edge(fp_name, finalize_name)
        graph.add_edge(finalize_name, end_name)
        graph.add_edge(finalize_copy_name, end_name)

        prev_end = end_name

    graph.set_finish_point(prev_end)
    return graph


@logged_run
def run_pipeline(config: PipelineConfig, run_name_override=None, *, until="floorplan") -> PipelineState:
    prefix = ["bootstrap_resources", "set_global_env_profile", "portable_setup_run_from_data",
              "portable_generate_outline", "portable_program_and_cores", "portable_generate_topology",
              "portable_plan_cut_sequence_per_floor"]
    stops = {"outline": 4, "program": 5, "topology": 6, "cuts": 7}
    scene_stops = {"structure": 1, "objects": 2, "layout": 3, "stairs": 4, "usd": 8}
    if until not in {*stops, *scene_stops, "floorplan"}:
        raise ValueError("until must be 'outline', 'program', 'topology', 'cuts', 'floorplan', 'structure', 'objects', 'layout', 'stairs' or 'usd'")
    if config.empty_building and until in {"objects", "layout"}:
        raise ValueError("empty building skips objects/layout; stop at structure or usd")
    initial = PipelineState(config=config)
    procedural = False
    if run_name_override:
        initial.portable["run_name_override"] = run_name_override
    if until in stops:
        graph = StateGraph(GraphState)
        stages = prefix[:stops[until]]
        for name in stages:
            if name == "set_global_env_profile":
                action = _wrap_set_global_env_profile()
            elif name == "bootstrap_resources" and until == "outline":
                action = _scene_node(lambda state: state)
            else:
                action = _wrap_node(name)
            graph.add_node(name, action)
        graph.set_entry_point(stages[0])
        for previous, current in zip(stages, stages[1:]):
            graph.add_edge(previous, current)
        graph.set_finish_point(stages[-1])
    else:
        graph = _build_floorplan_graph(config)
        if until in scene_stops:
            from ..scene.pipeline import SCENE_STAGES
            stages = SCENE_STAGES[:scene_stops[until]]
            if (until in {"objects", "layout", "stairs", "usd"} and not config.empty_building
                    and config.scene_config_path is not None):
                from ..assets.config import load_scene_config
                procedural = load_scene_config(config.scene_config_path).procedural is not None
                if not procedural:
                    from ..scene.pipeline import prepare_and_select_objects, prepare_select_and_place_floor
                    prepare = prepare_and_select_objects if until == "objects" else prepare_select_and_place_floor
                    stages = [("structure", prepare), *stages[2:]]
            previous = f"after_floor_{config.portable_floors}"
            graph.edges.discard((previous, END))
            for name, action in stages:
                if config.empty_building and name in {"objects", "layout"}:
                    continue
                graph.add_node(name, _scene_node(action, publish=name == "structure"))
                graph.add_edge(previous, name)
                previous = name
            graph.set_finish_point(previous)
    show_pipeline(stage_plan(until, empty_building=config.empty_building, procedural=procedural))
    with step("流水线"):
        result = graph.compile().invoke({"pipeline": initial}, config={"recursion_limit": config.recursion_limit})
    state = result["pipeline"]
    publish_floorplan_outputs(state)
    if until == "floorplan":
        # Keep the existing scene adapter's lookup without changing MANSION records.
        state.portable["floorplan_jsons"] = {int(idx): info["floorplan_json"]
            for idx, info in state.portable.get("per_floor_results", {}).items()}
    return state
