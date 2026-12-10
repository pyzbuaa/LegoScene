"""MANSION floorplan growth and sequential per-floor orchestration (Apache-2.0)."""

from __future__ import annotations

from ..progress import debug_print as print
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..layout.seed_expand import search_best_growth, visualize_layout_json
from ..planning.seed_specs import build_room_specs_from_seeds, compute_round_topology_constraints
from ..planning.seeds import generate_seed_plan_bbox
from ..progress import message, step
from .state import GraphState, PipelineState

def load_json_safely(path: Optional[str]) -> Optional[Dict[str, Any]]:
    """Safely load JSON file, returning None on error."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception as exc:
        print(f"[portable] Failed to read JSON: {path}: {exc}")
    return None


def ensure_layout_types(layout_path: Optional[str], topo_path: Optional[str]) -> Optional[str]:
    """Fill node types in layout_json using topology; ensure main/cores have correct type."""
    if not layout_path:
        return layout_path
    lp = Path(layout_path)
    if not lp.exists():
        return layout_path
    topo = load_json_safely(topo_path)
    if not topo:
        return layout_path

    id2type: Dict[str, str] = {}
    for n in topo.get("nodes", []) or []:
        if not isinstance(n, dict):
            continue
        nid = n.get("id")
        if nid is None:
            continue
        id2type[str(nid)] = str(n.get("type", "")).lower()

    main_id = next((i for i, t in id2type.items() if t == "main"), None)
    core_ids = [
        i
        for i, t in id2type.items()
        if t in ("stair", "elevator") or "stair" in t or "elev" in t or "lift" in t or "core" in t
    ]

    layout = load_json_safely(str(lp))
    if not layout:
        return layout_path
    nodes = layout.get("nodes")
    if isinstance(nodes, list):
        nd: Dict[str, Any] = {}
        for item in nodes:
            if not isinstance(item, dict):
                continue
            nid = str(item.get("id") or item.get("name") or "")
            if not nid:
                continue
            nd[nid] = dict(item)
            nd[nid]["id"] = nid
        nodes = nd
    if not isinstance(nodes, dict):
        return layout_path

    def _find_source(keys):
        for k, v in nodes.items():
            if not isinstance(v, dict):
                continue
            name = str(k).lower()
            if any(tok in name for tok in keys):
                if v.get("polygon"):
                    return k, v
            t = str(v.get("type", "")).lower()
            if any(tok in t for tok in keys):
                if v.get("polygon"):
                    return k, v
        return None, None

    if main_id and main_id not in nodes:
        _, src_val = _find_source(["main"])
        if src_val:
            nodes[main_id] = dict(src_val)
            nodes[main_id]["id"] = main_id

    core_keywords = ("stair", "elevator", "lift", "core")
    if core_ids:
        _, src_val = _find_source(core_keywords)
        for cid in core_ids:
            if cid in nodes:
                continue
            # First try reusing existing untyped/placeholder core node names
            legacy = None
            for k in list(nodes.keys()):
                kl = str(k).lower()
                if kl in core_keywords:
                    legacy = k
                    break
            if legacy is not None:
                nodes[cid] = nodes.pop(legacy)
                if isinstance(nodes[cid], dict):
                    nodes[cid]["id"] = cid
            elif src_val:
                nodes[cid] = dict(src_val)
                nodes[cid]["id"] = cid

    for nid, node in nodes.items():
        if not isinstance(node, dict):
            continue
        if not node.get("type"):
            topo_type = id2type.get(str(nid))
            if topo_type:
                node["type"] = topo_type
        if main_id and str(nid) == str(main_id):
            node["type"] = "main"
        if str(nid) in core_ids:
            tcur = str(node.get("type", "")).lower()
            if not tcur or tcur not in ("stair", "elevator"):
                node["type"] = id2type.get(str(nid), tcur or "stair")

    # Clean remaining core placeholder nodes with no topo match (stair/elevator names), using topo as source of truth
    for k in list(nodes.keys()):
        kl = str(k).lower()
        if kl in core_keywords and k not in core_ids and k not in id2type:
            nodes.pop(k, None)

    layout["nodes"] = nodes
    try:
        lp.write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"[portable] Failed to write layout types: {exc}")
        return layout_path
    return str(lp)


def _redirect_layout_with_types(layout_src: str, topo_path: str, floor_dir: Path) -> Optional[str]:
    """
    Copy layout/floorplan into floor_dir and fill type for nodes based on topology.
    Mirrors the behavior used by scripts/run_portable_multifloor_geom_render.py
    so that each floor has its own independent floorplan.json.
    """
    if not layout_src:
        return None
    try:
        lp = Path(layout_src)
    except Exception:
        return layout_src
    if not lp.exists():
        return layout_src
    tp = Path(topo_path) if topo_path else None
    topo: Dict[str, Any] = {}
    if tp and tp.exists():
        try:
            topo = json.loads(tp.read_text(encoding="utf-8"))
        except Exception:
            topo = {}
    id2type: Dict[str, str] = {}
    for n in topo.get("nodes", []) or []:
        if not isinstance(n, dict):
            continue
        nid = n.get("id")
        if nid is None:
            continue
        nid_str = str(nid)
        id2type[nid_str] = str(n.get("type", "")).lower()
    main_id = next((i for i, t in id2type.items() if t == "main"), None)
    core_ids = [
        i
        for i, t in id2type.items()
        if t in ("stair", "elevator") or "stair" in t or "elev" in t or "lift" in t or "core" in t
    ]

    # pick source floorplan
    fp_src = lp
    try:
        sibling = lp.with_name("floorplan.json")
        if sibling.exists():
            fp_src = sibling
    except Exception:
        pass
    dst = floor_dir / "floorplan.json"
    try:
        shutil.copyfile(fp_src, dst)
    except Exception:
        dst = fp_src

    try:
        layout = json.loads(Path(dst).read_text(encoding="utf-8"))
    except Exception:
        return str(dst)

    nodes = layout.get("nodes")
    if isinstance(nodes, list):
        nd: Dict[str, Any] = {}
        for item in nodes:
            if not isinstance(item, dict):
                continue
            nid = str(item.get("id") or item.get("name") or "")
            if not nid:
                continue
            nd[nid] = dict(item)
            nd[nid]["id"] = nid
        nodes = nd
    if not isinstance(nodes, dict):
        return str(dst)

    def _find_source(keys):
        for k, v in nodes.items():
            if not isinstance(v, dict):
                continue
            name = str(k).lower()
            if any(tok in name for tok in keys):
                if v.get("polygon"):
                    return k, v
            t = str(v.get("type", "")).lower()
            if any(tok in t for tok in keys):
                if v.get("polygon"):
                    return k, v
        return None, None

    if main_id and main_id not in nodes:
        _, src_val = _find_source(["main"])
        if src_val:
            nodes[main_id] = dict(src_val)
            nodes[main_id]["id"] = main_id

    if core_ids:
        _, src_val = _find_source(["stair", "elev", "lift", "core"])
        for cid in core_ids:
            if cid in nodes:
                continue
            if src_val:
                nodes[cid] = dict(src_val)
                nodes[cid]["id"] = cid

    for nid, node in nodes.items():
        if not isinstance(node, dict):
            continue
        if not node.get("type"):
            topo_type = id2type.get(str(nid))
            if topo_type:
                node["type"] = topo_type
        if main_id and str(nid) == str(main_id):
            node["type"] = "main"
        if str(nid) in core_ids:
            tcur = str(node.get("type", "")).lower()
            if not tcur or tcur not in ("stair", "elevator"):
                node["type"] = id2type.get(str(nid), tcur or "stair")

    layout["nodes"] = nodes
    try:
        Path(dst).write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        return str(dst)
    return str(dst)


def _wrap_prepare_floor(floor_idx: int):
    def _fn(state: GraphState) -> GraphState:
        ps = state["pipeline"]
        base_run = Path(ps.portable.get("root_run_dir") or ps.portable.get("run_dir") or ".")
        floor_dir = base_run / f"floor_{floor_idx}"
        floor_dir.mkdir(parents=True, exist_ok=True)
        scenes_dir = floor_dir / "scenes"
        scenes_dir.mkdir(parents=True, exist_ok=True)
        ps.portable["run_dir"] = str(floor_dir)
        ps.artifacts_dir = str(scenes_dir)
        ps.config.save_dir_base = str(scenes_dir)

        # copy map (reuse copy info from program_json)
        copy_map = ps.portable.get("copy_map") or {}
        if not copy_map:
            program_path = ps.portable.get("program_json")
            if program_path and Path(program_path).exists():
                try:
                    with open(program_path, "r", encoding="utf-8") as f:
                        program_obj = json.load(f)
                    for fl in program_obj.get("floors", []) or []:
                        try:
                            idx = int(fl.get("index", 0) or 0)
                            ref = fl.get("copy")
                            if ref is None:
                                continue
                            copy_map[idx] = int(ref)
                        except Exception:
                            continue
                    ps.portable["copy_map"] = copy_map
                except Exception:
                    copy_map = {}

        topo_map = ps.portable.get("topology_jsons") or {}
        topo_path = None
        try:
            topo_path = str(topo_map.get(floor_idx) or ps.portable.get("topology_json"))
        except Exception:
            topo_path = ps.portable.get("topology_json")
        if topo_path:
            ps.portable["topology_json"] = topo_path
            ps.config.portable_topology_json_path = topo_path

        layout_src = ps.portable.get("layout_json")
        png_src = ps.portable.get("layout_png")
        if floor_idx != 1:
            layout_src = ps.portable.get("others_json") or layout_src
            png_src = ps.portable.get("others_png") or png_src
        if layout_src:
            redirected = _redirect_layout_with_types(layout_src, topo_path, floor_dir)
            if redirected:
                layout_src = redirected
            ps.portable["layout_json"] = layout_src
            ps.portable["boundary_json"] = layout_src
            ps.portable["floorplan_json"] = layout_src
            ps.config.portable_layout_json_path = layout_src
        if png_src:
            ps.portable["layout_png"] = png_src
            ps.config.portable_layout_png_path = png_src

        ps.portable["current_floor"] = floor_idx
        if copy_map.get(floor_idx):
            ps.portable["skip_floor"] = True
            ps.portable["copy_from_floor"] = copy_map.get(floor_idx)
        else:
            ps.portable.pop("skip_floor", None)
            ps.portable.pop("copy_from_floor", None)

        # Clear cross-floor artifacts
        for k in [
            "seed_guidance_outputs",
            "seed_guidance_seeds",
            "seed_hints_json",
            "first_cut_plan_json",
            "first_cut_summary_json",
            "final_json",
            "final_png",
            "second_cut_json",
            "second_cut_png",
            "stage2_final_json",
            "stage2_final_png",
            "cut_topology_check",
        ]:
            ps.portable.pop(k, None)
        ps.config.portable_nodes_json_path = None
        ps.config.portable_nodes_png_path = None
        return {"pipeline": ps}

    _fn.__name__ = f"prepare_floor_{floor_idx}"
    return _fn


def _wrap_finalize_floor(floor_idx: int):
    def _fn(state: GraphState) -> GraphState:
        ps = state["pipeline"]
        if ps.portable.get("skip_floor"):
            print(f"[finalize_floor_{floor_idx}] ⚠️  skip_floor=True, not adding to per_floor_results")
            return {"pipeline": ps}
        per = ps.portable.setdefault("per_floor_results", {})
        run_dir = Path(ps.portable.get("run_dir") or ".")
        per[str(floor_idx)] = {
            "run_dir": str(run_dir),
            "final_json": ps.portable.get("final_json"),
            "final_png": ps.portable.get("final_png"),
            "topology_json": ps.portable.get("topology_json"),
            "floorplan_json": ps.portable.get("floorplan_json") or str(run_dir / "floorplan.json"),
        }
        print(f"[finalize_floor_{floor_idx}] ✓ Added to per_floor_results: final_json={ps.portable.get('final_json')}")
        return {"pipeline": ps}

    _fn.__name__ = f"finalize_floor_{floor_idx}"
    return _fn


def _wrap_finalize_copy_floor(floor_idx: int):
    def _fn(state: GraphState) -> GraphState:
        ps = state["pipeline"]
        copy_from = ps.portable.get("copy_from_floor")
        per = ps.portable.setdefault("per_floor_results", {})
        if copy_from is not None:
            ref = per.get(str(copy_from), {})
        else:
            ref = {}
        run_dir = Path(ps.portable.get("run_dir") or ".")
        per[str(floor_idx)] = {
            "run_dir": str(run_dir),
            "final_json": ref.get("final_json"),
            "final_png": ref.get("final_png"),
            "topology_json": ps.portable.get("topology_json"),
            "copied_from": copy_from,
            "floorplan_json": ref.get("floorplan_json") or str(run_dir / "floorplan.json"),
        }
        message(f"复用 F{copy_from} 户型", floor=floor_idx, stage="户型规划", substage="复用")
        return {"pipeline": ps}

    _fn.__name__ = f"finalize_copy_floor_{floor_idx}"
    return _fn


def portable_llm_growth(state: PipelineState) -> PipelineState:
    """Grow a layout from LLM seeds only; no Monte Carlo fallback."""
    cfg = state.config
    run_dir = Path(state.portable.get("run_dir") or ".")
    layout_json = state.portable.get("layout_json")
    current_floor = int(state.portable.get("current_floor", 1) or 1)
    topo_jsons = state.portable.get("topology_jsons") or {}
    topo_json = topo_jsons.get(current_floor) or state.portable.get("topology_json")
    if not layout_json:
        raise RuntimeError("LLM growth requires layout_json path")
    if not topo_json:
        raise RuntimeError("LLM growth requires topology_json path")

    # Ensure layout carries types (main/cores/rooms) based on topology
    layout_json = ensure_layout_types(layout_json, topo_json) or layout_json

    # Load cut plan and iterate rounds
    cut_plan_path = (
        state.portable.get("cut_plan_by_floor", {}).get(current_floor)
        or state.portable.get("cut_plan_floor_json")
        or state.portable.get("cut_plan_json")
        or state.portable.get("first_cut_plan_json")
    )
    cut_plan: Dict[str, Any]
    if isinstance(cut_plan_path, dict):
        cut_plan = cut_plan_path
        cut_plan_path = None
    else:
        if not cut_plan_path or not Path(str(cut_plan_path)).exists():
            raise RuntimeError("LLM growth requires a cut plan JSON path")
        cut_plan = json.load(open(str(cut_plan_path), "r", encoding="utf-8"))
    rounds = cut_plan.get("rounds") or []
    rounds_sorted = sorted(rounds, key=lambda rd: int(rd.get("round", 0) or 0))

    layout_obj = json.load(open(layout_json, "r", encoding="utf-8"))
    topo_obj = json.load(open(topo_json, "r", encoding="utf-8"))
    id2type = {str(n.get("id")): str(n.get("type", "")).lower() for n in topo_obj.get("nodes", []) if n.get("id") is not None}
    current_layout_path = Path(layout_json)
    trials = int(getattr(cfg, "seed_growth_trials", 200))
    seed_radius = int(getattr(cfg, "procthor_seed_radius", 2))
    grid_size = float(state.portable.get("preferred_grid_size") or cfg.portable_stage2_grid_size)
    max_retries = int(getattr(cfg, "seed_growth_max_retries", 1))
    min_width_cells = int(getattr(cfg, "seed_growth_min_width_cells", 1))
    max_aspect_ratio = getattr(cfg, "seed_growth_max_aspect_ratio", None)

    last_json = None
    last_png = None
    for rd in rounds_sorted:
        parent = rd.get("target_room_id") or rd.get("target")
        children = rd.get("children_room_ids") or rd.get("children") or []
        if not parent:
            continue
        round_id = int(rd.get("round", 0) or 0)
        nodes = layout_obj.get("nodes") or {}
        boundary = (nodes.get(str(parent)) or {}).get("polygon") or (nodes.get("main") or {}).get("polygon") or []
        if not boundary:
            raise RuntimeError(f"layout missing polygon for parent '{parent}' in round {round_id}")

        # write current layout_obj to ensure LLM sees updated polygons each round
        layout_for_round = run_dir / f"layout_round_{round_id}.json"
        with open(layout_for_round, "w", encoding="utf-8") as f:
            json.dump(layout_obj, f, ensure_ascii=False, indent=2)
        current_layout_path = layout_for_round

        with step(f"种子规划 {round_id}/{len(rounds_sorted)}", heartbeat=True,
                  floor=state.portable.get("current_floor"), room=str(parent), stage="户型规划",
                  substage=f"种子规划 {round_id}/{len(rounds_sorted)}"):
            res_seed = generate_seed_plan_bbox(
                layout_json=str(current_layout_path),
                parent_id=str(parent),
                target_ids=[str(c) for c in children],
                run_dir=run_dir,
                topo_json=str(topo_json),
                overview_png=None,
                llm=state.resources.llm,
                prompt_override=None,
                text_only=False,
                requirement=state.portable.get("requirement"),
                round_index=round_id,
            )
            seeds = res_seed.get("seeds") or []
            seed_path = run_dir / f"seed_hints_llm_round{round_id}.json"
            with open(seed_path, "w", encoding="utf-8") as f:
                json.dump(seeds, f, ensure_ascii=False, indent=2)
            raw_text = res_seed.get("raw_text")
            if raw_text:
                raw_path = run_dir / f"seed_llm_round{round_id}_raw.txt"
                with open(raw_path, "w", encoding="utf-8") as f:
                    f.write(str(raw_text))

        specs = build_room_specs_from_seeds(seeds, str(topo_json))
        topo_constraints = compute_round_topology_constraints(
            str(cut_plan_path) if cut_plan_path else "",
            str(topo_json),
            round_num=round_id,
            cut_plan_obj=cut_plan,
        )
        parent_type = id2type.get(str(parent), "")
        replace_ids = [str(parent)]
        if parent_type == "main":
            replace_ids.append("main")

        expand_json = run_dir / f"round{round_id}_llm_expand.json"
        expand_png = run_dir / f"round{round_id}_llm_expand.png"
        with step(f"几何生长 {round_id}/{len(rounds_sorted)}", heartbeat=True,
                  floor=state.portable.get("current_floor"), room=str(parent), stage="户型规划",
                  substage=f"几何生长 {round_id}/{len(rounds_sorted)}"):
            res_expand = search_best_growth(
                boundary,
                specs,
                trials=trials,
                seed_radius=seed_radius,
                grid_size=grid_size,
                min_width_cells=min_width_cells,
                max_aspect_ratio=(float(max_aspect_ratio) if max_aspect_ratio is not None else None),
                round_num=round_id,
                out_json=str(expand_json),
                layout_with_cores=layout_obj,
                topology_constraints=topo_constraints,
                max_retries=max_retries,
                replace_ids=replace_ids,
                parent_name=str(parent),
                parent_type=parent_type,
                energy_weights=None,
                clean_all_spurs=True,
            )
        visualize_layout_json(str(expand_json), str(expand_png))
        layout_obj = {"nodes": res_expand.get("nodes", {}), "total_area": res_expand.get("total_area", 0.0)}
        # update current layout path for next round
        with open(layout_for_round, "w", encoding="utf-8") as f:
            json.dump(layout_obj, f, ensure_ascii=False, indent=2)
        current_layout_path = layout_for_round
        last_json = expand_json
        last_png = expand_png
        state.portable[f"round{round_id}_topology_score"] = res_expand.get("topology_score")
        state.portable[f"round{round_id}_topology_satisfied"] = res_expand.get("topology_satisfied")

    if last_json:
        state.portable["final_json"] = str(last_json)
        state.portable["final_png"] = str(last_png) if last_png else None
        state.config.portable_nodes_json_path = str(last_json)
    return state


def _wrap_floor_router():
    def _fn(state: GraphState) -> str:
        ps = state["pipeline"]
        return "copy" if ps.portable.get("skip_floor") else "run"

    _fn.__name__ = "floor_router"
    return _fn


def _wrap_passthrough(name: str):
    def _fn(state: GraphState) -> GraphState:
        return state

    _fn.__name__ = name
    return _fn
