"""MANSION pipeline stages with local imports and deferred LLM initialization.

Adapted from MANSION (Apache-2.0), pipeline/nodes/portable_setup*.py.
The outline, program, material and core-processing logic is retained.
"""

from __future__ import annotations

import json
import os
import re
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from ..layout.outline import generate_outline, is_even_grid_aligned, _shoelace_area, _save_png
from ..llm import OpenAIWrapper
from ..progress import step, attach_run_directory, debug_print as print
from ..planning.program import BuildingProgramPlanner
from ..planning.cores import run as validate_run
from ..planning.topology import TopologyBubblePlanner
from ..planning.cutting import _build_cut_sequence_from_topology
from .state import PipelineState


def set_global_env_profile(state: PipelineState) -> PipelineState:
    ps = state
    seed = int(time.time())
    random.seed(seed)
    # Pick a global skybox / time-of-day
    skybox = random.choice(
        [
            "Sky1",
            "Sky2",
            "SkyAlbany",
            "SkyAlbanyHill",
            "SkyDalyCity",
            "SkyEmeryville",
            "SkyGarden",
            "SkyTropical",
            "SkyGasworks",
            "SkyMosconeCenter",
            "SkyMountain",
            "SkyOakland",
            "SkySeaStacks",
            "SkySFCityHall",
            "Sky2Dusk",
            "SkySunset",
        ]
    )
    time_of_day = random.choice(["Midday", "GoldenHour", "BlueHour"])

    # Set unified lighting parameters
    dir_rgb = {"Midday": (1.0, 1.0, 1.0), "GoldenHour": (1.0, 0.85, 0.75), "BlueHour": (0.7, 0.85, 1.0)}
    dir_rot = {
        "Midday": (66, 75, 0),
        "GoldenHour": (6, -166, 0),
        "BlueHour": (82, -30, 0),
    }
    directional = {
        "intensity": 1.0,
        "rgb": {"r": dir_rgb[time_of_day][0], "g": dir_rgb[time_of_day][1], "b": dir_rgb[time_of_day][2]},
        "rotation": {"x": dir_rot[time_of_day][0], "y": dir_rot[time_of_day][1], "z": dir_rot[time_of_day][2]},
    }
    point = {
        "intensity": 0.75,
        "range": 15,
        "rgb": {"r": 1.0, "g": 0.855, "b": 0.722},
    }

    ps.portable["env_seed"] = seed
    ps.portable["reuse_skybox"] = {"skybox": skybox, "timeOfDay": time_of_day}
    ps.portable["lighting_profile"] = {"directional": directional, "point": point}
    return ps


def _sanitize_name(text: str) -> str:
    if not text:
        return "portable"
    clean = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "_", text.strip())
    clean = clean.strip("_")
    return clean or "portable"


def portable_setup_run_from_data(state: PipelineState) -> PipelineState:
    """Setup portable run dir with timestamp to avoid concurrent conflicts.

    Priority for run name:
    1) state.portable.run_name_override
    2) env PORTABLE_RUN_NAME
    3) cfg.portable_requirement or cfg.query

    Timestamp behavior:
    - By default, adds timestamp suffix to avoid concurrent conflicts
    - Set PORTABLE_NO_TIMESTAMP=1 to disable timestamp (for deterministic batch runs)
    """
    cfg = state.config
    if cfg.scene_config_path is not None:
        from ..assets.config import load_asset_catalog, load_scene_config
        state.resources.scene_config = load_scene_config(cfg.scene_config_path)
        if not cfg.empty_building:
            state.resources.assets = load_asset_catalog(cfg.scene_config_path)
    requirement = cfg.portable_requirement or cfg.query
    floors = max(1, int(cfg.portable_floors))
    raw_area = cfg.portable_area if cfg.portable_area is not None else float(cfg.experimental_average_room_size or 3) * 30.0
    effective_area = raw_area

    base_dir = Path(cfg.portable_output_dir or "llm_planning_output")
    base_dir.mkdir(parents=True, exist_ok=True)

    run_name = (
        state.portable.get("run_name_override")
        or os.environ.get("PORTABLE_RUN_NAME")
        or requirement
        or cfg.query
        or "portable"
    )
    run_name = _sanitize_name(str(run_name))

    # Add timestamp suffix by default to avoid concurrent conflicts, unless explicitly disabled
    if not os.environ.get("PORTABLE_NO_TIMESTAMP"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{run_name}_{timestamp}"

    output_run_dir = base_dir / run_name
    run_dir = output_run_dir / "temp"
    run_dir.mkdir(parents=True, exist_ok=True)
    attach_run_directory(output_run_dir)

    state.portable.update(
        {
            "requirement": requirement,
            "floors": floors,
            "area": float(effective_area),
            "area_raw": float(raw_area),
            "run_dir": str(run_dir.resolve()),
            "root_run_dir": str(run_dir.resolve()),
            "output_run_dir": str(output_run_dir.resolve()),
            "default_floor_design": cfg.portable_default_floor_design,
            "default_wall_design": cfg.portable_default_wall_design,
        }
    )
    state.config.portable_layout_json_path = None
    state.config.portable_nodes_json_path = None
    return state


def portable_generate_outline(state: PipelineState) -> PipelineState:
    """Generate or load the building outline polygon."""
    cfg = state.config
    run_dir = Path(state.portable["run_dir"])
    area = state.portable.get("area", 200.0)
    # Original target area (unscaled), used to prompt the LLM with real GFA
    area_raw = float(state.portable.get("area_raw") or area)
    seed = cfg.portable_outline_seed
    external_json = cfg.portable_outline_json_path

    # Outline source priority:
    # 1) PORTABLE_OUTLINE_POOL_DIR env var: randomly pick a json and scale to target area
    # 2) portable_outline_json_path (external file)
    # 3) Randomly generate
    pool_dir = os.environ.get("PORTABLE_OUTLINE_POOL_DIR")
    if not pool_dir:
        default_pool = Path("boundary_pool").resolve()
        if default_pool.is_dir():
            pool_dir = str(default_pool)
    if pool_dir and os.path.isdir(pool_dir):
        try:
            pool_paths = sorted([p for p in Path(pool_dir).glob("*.json") if p.is_file()])
            if pool_paths:
                # Prefer explicit caller-provided KEY, then portable.seed/portable_outline_seed, then fallback to requirement/query
                pool_key = os.environ.get("PORTABLE_OUTLINE_KEY")
                if not pool_key:
                    if state.portable.get("seed") is not None:
                        pool_key = str(state.portable.get("seed"))
                    elif cfg.portable_outline_seed is not None:
                        pool_key = str(cfg.portable_outline_seed)
                if not pool_key:
                    pool_key = state.portable.get("requirement") or cfg.portable_requirement or cfg.query
                picked = None
                if pool_key:
                    import hashlib
                    # Use pool_key directly for deterministic selection
                    key_bytes = f"{pool_key}".encode("utf-8", errors="ignore")
                    digest = hashlib.md5(key_bytes).hexdigest()
                    idx = int(digest, 16) % len(pool_paths)
                    picked = pool_paths[idx]
                    print(f"[portable] Selected outline {picked.name} for key={pool_key} (hash={digest[:8]})")
                else:
                    import random
                    picked = random.choice(pool_paths)
                    print(f"[portable] Randomly selected outline {picked.name}")
                print(f"[portable] Using pooled outline: {picked}")
                from ..layout.outline import load_and_scale_outline
                coords = load_and_scale_outline(str(picked), target_area=float(area))
            else:
                print(f"[portable] Pool empty at {pool_dir}; fallback to generate with seed={seed}")
                coords = generate_outline(target_area=float(area), seed=seed)
        except Exception as exc:  # noqa: BLE001
            print(f"[portable] pool outline failed ({exc}); fallback to generate with seed={seed}")
            coords = generate_outline(target_area=float(area), seed=seed)
    elif external_json and os.path.exists(external_json):
        from ..layout.outline import load_and_scale_outline
        print(f"[portable] Using external outline from: {external_json}")
        coords = load_and_scale_outline(external_json, target_area=float(area))
    else:
        coords = generate_outline(target_area=float(area), seed=seed)

    final_area = _shoelace_area(coords)
    # Under unified scaling, outline geometric area approximates real planned area
    scale_factor = 1.0
    real_world_total_area = float(final_area)

    layout = {
        "nodes": {
            "main": {
                "polygon": [[float(x), float(y)] for (x, y) in coords],
                "area": final_area,
            }
        },
        "total_area": final_area,
        # meta is only for LLM/debug use: real_world_total_area is the "actual planned area"
        "meta": {
            "effective_area_for_geometry": float(area),
            "raw_target_area": float(area_raw),
            "scale_factor": float(scale_factor),
            "real_world_total_area": float(real_world_total_area),
        },
    }

    layout_path = run_dir / "floor_polygon.json"
    layout_png = run_dir / "floor_polygon.png"
    layout_path.parent.mkdir(parents=True, exist_ok=True)
    with open(layout_path, "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=2)
    try:
        _save_png(coords, layout_png)
    except Exception as exc:  # noqa: BLE001
        print(f"[portable] Outline PNG save failed: {exc}")

    state.portable["layout_json"] = str(layout_path)
    state.portable["boundary_json"] = str(layout_path)
    state.portable["layout_png"] = str(layout_png)
    state.config.portable_layout_json_path = str(layout_path)
    state.config.portable_layout_png_path = str(layout_png)

    # Auto-select grid_size based on whether all vertices are multiples of 2.
    # Even-aligned outlines are safe for grid_size=2.0 (cell centers at odd integers
    # never land exactly on even-integer polygon edges → poly.touches never fires).
    # Non-aligned outlines fall back to grid_size=1.0 to avoid boundary violations.
    preferred_grid_size = 2.0 if is_even_grid_aligned(coords) else 1.0
    state.portable["preferred_grid_size"] = preferred_grid_size
    print(f"[portable] Outline even-grid aligned: {preferred_grid_size == 2.0} → grid_size={preferred_grid_size}")

    return state


def portable_building_program(state: PipelineState) -> PipelineState:
    cfg = state.config
    run_dir = Path(state.portable["run_dir"])
    layout_json = state.portable["layout_json"]
    layout_png = state.portable.get("layout_png")
    requirement = state.portable.get("requirement", cfg.query)
    floors = state.portable.get("floors", cfg.portable_floors)

    planner = BuildingProgramPlanner(
        output_dir=str(run_dir),
        llm=state.resources.llm
    )
    program = planner.run(
        str(layout_json),
        str(layout_png) if layout_png else str(layout_json),
        floors=int(floors),
        requirement=requirement,
        include_materials=False,
        output_basename="building_program_nomaterials",
    )
    if not program:
        raise RuntimeError("Building program generation failed")

    # capture building-level floor height if provided
    try:
        fh = program.get("floor_height_m")
        if fh is not None:
            state.portable["floor_height"] = float(fh)
    except Exception:
        pass

    program_base_path = run_dir / "building_program_nomaterials.json"
    state.portable["program_json_base"] = str(program_base_path)
    # Keep a pointer for downstream node; final building_program.json will be written after materials
    state.portable["program_json"] = str(program_base_path)
    return state


def portable_fill_materials(state: PipelineState) -> PipelineState:
    cfg = state.config
    run_dir = Path(state.portable["run_dir"])
    requirement = state.portable.get("requirement", cfg.query)
    floors = state.portable.get("floors", cfg.portable_floors)
    program_base_path = state.portable.get("program_json_base") or (run_dir / "building_program_nomaterials.json")

    planner = BuildingProgramPlanner(
        output_dir=str(run_dir),
        llm=state.resources.llm
    )
    program = planner.run_materials(
        str(program_base_path),
        requirement=requirement,
        floors=int(floors),
    )
    if not program:
        raise RuntimeError("Building material enrichment failed")

    try:
        fh = program.get("floor_height_m")
        if fh is not None:
            state.portable["floor_height"] = float(fh)
    except Exception:
        pass

    program_path = run_dir / "building_program.json"
    state.portable["program_json"] = str(program_path)
    state.config.portable_program_json_path = str(program_path)
    return state


def portable_validate_cores(state: PipelineState) -> PipelineState:
    cfg = state.config
    run_dir = Path(state.portable["run_dir"])
    program_path = state.portable["program_json"]
    layout_json = state.portable["layout_json"]

    enable_snap = bool(getattr(cfg, "portable_core_snap_to_boundary", False))
    if cfg.portable_floor_height is not None:
        program = json.loads(Path(program_path).read_text())
        program["floor_height_m"] = cfg.portable_floor_height
        Path(program_path).write_text(json.dumps(program, ensure_ascii=False, indent=2))
        state.portable["floor_height"] = cfg.portable_floor_height
    result = validate_run(
        str(program_path),
        str(layout_json),
        str(run_dir),
        llm=state.resources.llm,
        enable_snap=enable_snap,
        single_output=True,
        geometry=state.resources.scene_config.geometry if state.resources.scene_config else None,
    )

    def _pick_polygon(res: Dict[str, Any], key_candidates: tuple[str, ...]) -> Optional[str]:
        for k in key_candidates:
            v = res.get(k)
            if v:
                return str(v)
        return None

    polygon_json = _pick_polygon(result, ("floor_polygon_json", "polygon_json", "floor_json", "floor1_json", "others_json")) or state.portable.get("layout_json")
    polygon_png = _pick_polygon(result, ("floor_polygon_png", "polygon_png", "floor_png", "floor1_png", "others_png")) or state.portable.get("layout_png")

    if not polygon_json:
        raise RuntimeError("validate_cores did not produce a polygon json")

    # Overwrite unified floor_polygon.{json,png} shared by all floors
    unified_json = run_dir / "floor_polygon.json"
    unified_png = run_dir / "floor_polygon.png"
    try:
        with open(polygon_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        with open(unified_json, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        print(f"[portable] failed to write floor_polygon.json: {exc}")
        unified_json = Path(polygon_json)
    try:
        if polygon_png and Path(polygon_png).exists():
            Path(unified_png).write_bytes(Path(polygon_png).read_bytes())
    except Exception:
        unified_png = polygon_png

    # Clean redundant floor1/other outputs to reduce directory noise
    for extra_key in ("floor1_json", "others_json", "floor1_png", "others_png"):
        extra_path = result.get(extra_key)
        try:
            if extra_path and Path(extra_path).exists():
                Path(extra_path).unlink()
        except Exception:
            pass

    state.portable.update({
        "layout_json": str(unified_json),
        "layout_png": str(unified_png) if unified_png else None,
        # Reuse the unified polygon for other floors as well
        "others_json": str(unified_json),
        "others_png": str(unified_png) if unified_png else None,
        "boundary_json": str(unified_json),
    })
    if json.loads(Path(program_path).read_text()).get("vertical_connectivity", {}).get("cores"):
        state.portable["preferred_grid_size"] = 1.0
    state.config.portable_layout_json_path = str(unified_json)
    if unified_png:
        state.config.portable_layout_png_path = str(unified_png)

    return state


def portable_program_and_cores(state: PipelineState) -> PipelineState:
    with step("建筑功能规划", stage="建筑规划", substage="功能规划"):
        state = portable_building_program(state)
    with step("材质规划", stage="建筑规划", substage="材质规划"):
        state = portable_fill_materials(state)
    with step("核心区域校验", stage="建筑规划", substage="核心区域"):
        state = portable_validate_cores(state)
    return state


def portable_generate_topology(state: PipelineState) -> PipelineState:
    cfg = state.config
    run_dir = Path(state.portable["run_dir"])
    program_path = state.portable["program_json"]
    floor1_json = state.portable["layout_json"]
    floor1_png = state.portable.get("layout_png")
    # Use the unified outline: other floors also reuse floor1
    others_json = state.portable.get("others_json") or floor1_json
    others_png = state.portable.get("others_png") or floor1_png
    requirement = state.portable.get("requirement", cfg.query)

    planner = TopologyBubblePlanner(
        output_dir=str(run_dir),
        workers=getattr(cfg, "portable_topology_workers", None),
        llm=state.resources.llm
    )
    planner.default_floor_design = state.portable.get("default_floor_design")
    planner.default_wall_design = state.portable.get("default_wall_design")
    results = planner.plan_from_program(
        str(program_path),
        str(floor1_json),
        str(others_json) if others_json else None,
        img_floor1=str(floor1_png) if floor1_png else None,
        img_others=str(others_png) if others_png else None,
        workers=getattr(cfg, "portable_topology_workers", None),
        user_requirement=requirement,
    )

    floor1_result = results.get(1)
    if not floor1_result:
        raise RuntimeError("Topology planner did not return floor 1 result")

    topo_json = Path(floor1_result["json"])
    state.portable["topology_json"] = str(topo_json)
    try:
        state.portable["topology_jsons"] = {int(k): v.get("json") for k, v in results.items()}
    except Exception:
        state.portable["topology_jsons"] = {1: str(topo_json)}
    state.config.portable_topology_json_path = str(topo_json)

    return state


def portable_plan_cut_sequence(state: PipelineState) -> PipelineState:
    """Plan multiple cut rounds per floor based on topology."""
    run_dir = Path(state.portable.get("run_dir") or ".")

    topo_map: Dict[int, str] = {}
    raw_map = state.portable.get("topology_jsons")
    if isinstance(raw_map, dict):
        try:
            topo_map = {int(k): str(v) for k, v in raw_map.items()}
        except Exception:
            topo_map = {}
    if not topo_map and state.portable.get("topology_json"):
        topo_map = {1: str(state.portable["topology_json"])}

    if not topo_map:
        topo_json = state.config.portable_topology_json_path
        if topo_json and os.path.exists(topo_json):
            topo_map = {1: str(topo_json)}

    if not topo_map:
        print("[portable] Cut plan not generated: no topology JSONs found")
        return state

    cut_plan_map: Dict[int, Dict[str, Any]] = {}
    cut_plan_paths: Dict[int, str] = {}

    for idx, topo_path in sorted(topo_map.items()):
        if not topo_path or not os.path.exists(topo_path):
            continue
        plan = _build_cut_sequence_from_topology(topo_path)
        if not plan:
            print(f"[portable] Cut plan not generated for floor {idx} (topology missing or invalid)")
            continue
        out_path = run_dir / f"cut_plan_floor_{idx}.json"
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(plan, f, ensure_ascii=False, indent=2)
            cut_plan_map[idx] = plan
            cut_plan_paths[idx] = str(out_path)
        except Exception as exc:  # noqa: BLE001
            print(f"[portable] Failed to write cut_plan_floor_{idx}.json: {exc}")

    if not cut_plan_map:
        print("[portable] Cut plan not generated for any floor")
        return state

    if 1 in cut_plan_map:
        state.portable["cut_plan"] = cut_plan_map[1]
    if 1 in cut_plan_paths:
        state.portable["cut_plan_json"] = cut_plan_paths[1]

    state.portable["cut_plan_by_floor"] = cut_plan_map
    state.portable["cut_plan_jsons"] = cut_plan_paths
    return state


def portable_plan_cut_sequence_per_floor(state: PipelineState) -> PipelineState:
    return portable_plan_cut_sequence(state)
