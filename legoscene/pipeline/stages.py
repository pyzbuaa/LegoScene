"""User-facing stage names and the stages selected for this invocation."""

NODE_PROGRESS = {
    "bootstrap_resources": ("初始化", None),
    "portable_setup_run_from_data": ("初始化", None),
    "portable_generate_outline": ("建筑规划", "轮廓"),
    "portable_program_and_cores": ("建筑规划", None),
    "portable_generate_topology": ("户型规划", "拓扑"),
    "portable_plan_cut_sequence_per_floor": ("户型规划", "切分顺序"),
    "portable_llm_growth": ("户型规划", "房间划分"),
    "portable_build_floorplan": ("户型规划", "汇总"),
}

SCENE_PROGRESS = {
    "structure": "结构生成", "objects": "资产选型", "layout": "家具摆放",
    "stairs": "楼梯生成", "usd": "USD 导出",
}


def stage_plan(until, *, empty_building=False, procedural=False, resume=False):
    """Describe actual stages, including early stops, resume and empty buildings."""
    plan = []
    if not resume:
        children = ["轮廓"]
        if until != "outline":
            children += ["功能规划", "材质规划", "核心区域"]
        plan.append(("建筑规划", children))
        if until in {"outline", "program"}:
            return plan
        children = ["拓扑"]
        if until != "topology":
            children.append("切分顺序")
        if until not in {"topology", "cuts"}:
            children += ["种子规划", "几何生长", "汇总"]
        plan.append(("户型规划", children))
        if until in {"topology", "cuts", "floorplan"}:
            return plan
    plan.append(("结构生成", ["墙体", "门洞", "窗户"]))
    if until == "structure":
        return plan
    if not empty_building:
        plan.append(("资产选型", ["参数采样"] if procedural else ["规划检索", "审核", "必要时补救"]))
        if until == "objects":
            return plan
        plan.append(("家具摆放", ["布局求解与校验"] if procedural else ["约束规划", "布局求解"]))
        if until == "layout":
            return plan
    plan.append(("楼梯生成", []))
    if until == "usd":
        plan.append(("USD 导出", []))
    return plan
