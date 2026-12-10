"""Adapted from MANSION (Apache-2.0); simulator-independent geometry helpers."""

from __future__ import annotations

from ..progress import debug_print as print
from typing import Any, Dict, List, Optional

from ..pipeline.state import PipelineState
from ..pipeline.io import save_scene_snapshot


def _shoelace_area2(poly: List[List[float]]) -> float:
    if not poly:
        return 0.0
    pts = [(float(p[0]), float(p[1])) for p in poly]
    if len(pts) < 3:
        return 0.0
    area = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def portable_build_floorplan(state: PipelineState) -> PipelineState:
    """Aggregate boundary, room polygons and topology into floorplan.json."""

    import json
    import os
    from pathlib import Path

    # Locate run_dir and relevant artifacts
    run_dir = Path(state.portable.get("run_dir") or ".")
    layout_json = state.config.portable_layout_json_path or state.portable.get("layout_json") or state.portable.get("boundary_json")
    final_json = (
        state.portable.get("final_json")
        or state.portable.get("second_cut_json")
        or state.config.portable_nodes_json_path
    )
    topo_json = state.config.portable_topology_json_path or state.portable.get("topology_json")

    boundary_poly: List[List[float]] = []
    # Prefer explicit layout/boundary JSON
    if layout_json and os.path.exists(layout_json):
        try:
            with open(layout_json, "r", encoding="utf-8") as f:
                layout_obj = json.load(f)
            if isinstance(layout_obj, dict):
                # First choice: explicit boundary field (keeps cores intact)
                bnd = layout_obj.get("boundary") or {}
                poly = bnd.get("polygon")
                if isinstance(poly, list) and poly:
                    boundary_poly = [[float(p[0]), float(p[1])] for p in poly]
                # Fallback: main polygon
                if not boundary_poly:
                    nodes_obj = layout_obj.get("nodes") or {}
                    main = nodes_obj.get("main") or {}
                    poly2 = main.get("polygon")
                    if isinstance(poly2, list) and poly2:
                        boundary_poly = [[float(p[0]), float(p[1])] for p in poly2]
        except Exception as exc:
            print(f"[portable] floorplan: failed reading layout_json {layout_json}: {exc}")

    # Fallback: boundary polygon previously cached on state
    if not boundary_poly:
        fallback = state.portable.get("boundary_polygon")
        if isinstance(fallback, list) and fallback:
            try:
                boundary_poly = [[float(p[0]), float(p[1])] for p in fallback]
            except Exception:
                boundary_poly = []

    # Collect room polygons from final_json
    rooms_in: Dict[str, Any] = {}
    if final_json and os.path.exists(final_json):
        try:
            with open(final_json, "r", encoding="utf-8") as f:
                final_obj = json.load(f)
            rooms_in = (final_obj.get("nodes") or {}) if isinstance(final_obj, dict) else {}
        except Exception as exc:
            print(f"[portable] floorplan: failed reading final_json {final_json}: {exc}")

    # Optional topology open_relation mapping
    open_rel: Dict[str, str] = {}
    topo_floor_mat: Dict[str, str] = {}
    topo_wall_mat: Dict[str, str] = {}
    topo_nodes_raw: List[Dict[str, Any]] = []
    topo_edges_raw: List[Dict[str, Any]] = []
    if topo_json and os.path.exists(topo_json):
        try:
            with open(topo_json, "r", encoding="utf-8") as f:
                topo = json.load(f)
            topo_nodes_raw = list(topo.get("nodes", []) or [])
            topo_edges_raw = list(topo.get("edges", []) or [])
            for n in topo_nodes_raw:
                rid = str(n.get("id") or "").strip()
                if not rid:
                    continue
                rel = n.get("open_relation")
                if isinstance(rel, str) and rel:
                    open_rel[rid] = rel
                fd = n.get("floor_material") or n.get("floor_design")
                wd = n.get("wall_material") or n.get("wall_design")
                if isinstance(fd, str) and fd.strip():
                    topo_floor_mat[rid] = str(fd).strip()
                if isinstance(wd, str) and wd.strip():
                    topo_wall_mat[rid] = str(wd).strip()
        except Exception as exc:
            print(f"[portable] floorplan: failed reading topology {topo_json}: {exc}")

    # Build nodes payload with area and open_relation
    nodes_out: Dict[str, Dict[str, Any]] = {}
    stair_present = False
    elevator_present = False
    cfg = state.config
    default_floor = getattr(cfg, "portable_default_floor_design", "warm oak hardwood, matte")
    default_wall = getattr(cfg, "portable_default_wall_design", "soft beige drywall, smooth")

    for rid, data in rooms_in.items():
        poly = data.get("polygon") if isinstance(data, dict) else None
        if not isinstance(poly, list) or len(poly) < 3:
            continue
        poly2 = [[float(p[0]), float(p[1])] for p in poly]
        rid_str = str(rid)
        rid_l = rid_str.lower()
        if "stair" in rid_l:
            stair_present = True
        if "elevator" in rid_l:
            elevator_present = True
        # Initially collect polygons keyed by id; final node objects will be built from topology nodes list
        nodes_out[rid_str] = {
            "polygon": poly2,
            "open_relation": open_rel.get(rid_str, "unknown"),
            "floor_material": topo_floor_mat.get(rid_str, default_floor),
            "wall_material": topo_wall_mat.get(rid_str, default_wall),
        }

    # Ensure stair/elevator are represented; try to source from layout_json 'nodes'
    # Check if stair/elevator polygons are missing or empty, and fill from layout_json if needed
    def _has_valid_polygon(rid: str) -> bool:
        node_data = nodes_out.get(rid)
        if not node_data:
            return False
        poly = node_data.get("polygon")
        return isinstance(poly, list) and len(poly) >= 3

    if layout_json and os.path.exists(layout_json):
        try:
            with open(layout_json, "r", encoding="utf-8") as f:
                layout_obj2 = json.load(f)
            ln = (layout_obj2.get("nodes") or {}) if isinstance(layout_obj2, dict) else {}
            for k, v in ln.items():
                kid = str(k)
                kl = kid.lower()
                is_stair = "stair" in kl
                is_elevator = "elevator" in kl

                # Fill stair/elevator polygon if missing or empty
                if is_stair:
                    # Check if we need to fill: not present OR present but polygon is empty
                    need_fill = not stair_present or not _has_valid_polygon(kid)
                    if need_fill:
                        poly = v.get("polygon") if isinstance(v, dict) else None
                        if isinstance(poly, list) and len(poly) >= 3:
                            poly2 = [[float(p[0]), float(p[1])] for p in poly]
                            nodes_out[kid] = {
                                "polygon": poly2,
                                "open_relation": open_rel.get(kid, "unknown"),
                                "floor_material": topo_floor_mat.get(kid, default_floor),
                                "wall_material": topo_wall_mat.get(kid, default_wall),
                            }
                            stair_present = True
                elif is_elevator:
                    # Check if we need to fill: not present OR present but polygon is empty
                    need_fill = not elevator_present or not _has_valid_polygon(kid)
                    if need_fill:
                        poly = v.get("polygon") if isinstance(v, dict) else None
                        if isinstance(poly, list) and len(poly) >= 3:
                            poly2 = [[float(p[0]), float(p[1])] for p in poly]
                            nodes_out[kid] = {
                                "polygon": poly2,
                                "open_relation": open_rel.get(kid, "unknown"),
                                "floor_material": topo_floor_mat.get(kid, default_floor),
                                "wall_material": topo_wall_mat.get(kid, default_wall),
                            }
                            elevator_present = True
        except Exception as exc:
            print(f"[portable] floorplan: failed to import stair/elevator from layout: {exc}")

    # Build nodes list mirroring topology node attributes (+ polygon).
    # Keep main/stair/elevator fixed while aligning by area where applicable.
    # Prefer topology node ordering and attributes; fallback to nodes_out.
    # If counts differ, apply minimal alignment.
    nodes_list: List[Dict[str, Any]] = []
    polygon_map: Dict[str, List[List[float]]] = {k: v.get("polygon") for k, v in nodes_out.items()}
    elevator_polys = [p for k, p in polygon_map.items() if isinstance(p, list) and len(p) >= 3 and "elevator" in str(k).lower()]
    stair_polys = [p for k, p in polygon_map.items() if isinstance(p, list) and len(p) >= 3 and "stair" in str(k).lower()]

    def _poly_area2(poly: Optional[List[List[float]]]) -> float:
        try:
            return _shoelace_area2(poly or [])
        except Exception:
            return 0.0

    if topo_nodes_raw:
        assigned: Dict[str, List[List[float]]] = {}
        protected_ids: List[str] = []

        # Priority: consume polygons with direct ID hit first to avoid bad area-based matches later
        for n in topo_nodes_raw:
            rid = str(n.get("id") or "").strip()
            if not rid:
                continue
            direct_poly = polygon_map.get(rid)
            if direct_poly:
                assigned[rid] = direct_poly
                # Mark as assigned so later area matching does not overwrite it
                protected_ids.append(rid)

        # 1) Protected fixed mapping: main/stair/elevator (keep old logic, but do not override direct matches)
        import re as _re
        protected_ids = list(set(protected_ids))
        for n in topo_nodes_raw:
            rid = str(n.get("id") or "").strip()
            t = str(n.get("type") or "").lower().strip()
            if t in ("main", "stair", "elevator"):
                if rid not in protected_ids:
                    protected_ids.append(rid)
                # exact or base fallback
                poly = assigned.get(rid) or polygon_map.get(rid)
                if not poly:
                    base = _re.sub(r"_[0-9]+$", "", rid)
                    poly = assigned.get(base) or polygon_map.get(base)
                assigned[rid] = poly or []

        # 2) Output directly in topology order. For non-protected nodes, skip area reordering:
        #    resolve polygon by id/base-name first; leave empty if unresolved.
        # Track which IDs from nodes_out (polygon_map) have been used to provide geometry
        consumed_source_ids = set()

        for n in topo_nodes_raw:
            rid = str(n.get("id") or "").strip()
            if not rid:
                continue
            ntype = str(n.get("type") or "").lower().strip()

            # Try to resolve polygon
            poly = assigned.get(rid)
            if poly:
                # If assigned via protection/direct match, mark it consumed if it came from nodes_out
                if rid in polygon_map: consumed_source_ids.add(rid)

            if not poly:
                poly = polygon_map.get(rid)
                if poly:
                    consumed_source_ids.add(rid)

            if not poly:
                base = _re.sub(r"_[0-9]+$", "", rid)
                poly = polygon_map.get(base)
                if poly:
                    consumed_source_ids.add(base)
                else:
                    poly = []

            # Fallback: if topology marks elevator/stair but no polygon matched, reuse any existing elevator/stair polygon
            if (not poly or len(poly) < 3) and ntype == "elevator" and elevator_polys:
                poly = elevator_polys[0]
            if (not poly or len(poly) < 3) and ntype == "stair" and stair_polys:
                poly = stair_polys[0]

            # area partitions are abstract grouping nodes and should not become physical rooms in final floorplan
            if ntype == "area":
                poly = []

            node_obj: Dict[str, Any] = {
                "id": rid,
                "type": n.get("type"),
                "floor_material": topo_floor_mat.get(rid, default_floor),
                "wall_material": topo_wall_mat.get(rid, default_wall),
                "open_relation": open_rel.get(rid, "unknown"),
                "polygon": poly,
            }
            nodes_list.append(node_obj)

        # 5) Append rooms present in nodes_out but missing from topology (e.g., missing elevator/stair in topo)
        # Skip if ID is already in topo OR if it was consumed as a source for another topo node (e.g. stair -> stair_1)
        topo_ids = {str(n.get("id") or "").strip() for n in topo_nodes_raw}
        for rid, info in nodes_out.items():
            rid_str = str(rid)
            if rid_str in topo_ids:
                continue
            if rid_str in consumed_source_ids:
                continue

            nodes_list.append({
                "id": rid,
                "type": None,
                "floor_material": info.get("floor_material", default_floor),
                "wall_material": info.get("wall_material", default_wall),
                "open_relation": info.get("open_relation", "unknown"),
                "polygon": info.get("polygon") or [],
            })
    else:
        for rid, info in nodes_out.items():
            nodes_list.append({
                "id": rid,
                "type": None,
                "floor_material": info.get("floor_material", default_floor),
                "wall_material": info.get("wall_material", default_wall),
                "open_relation": info.get("open_relation", "unknown"),
                "polygon": info.get("polygon") or [],
            })

    # Final sanitize of open_relation policy on nodes_list
    for n in nodes_list:
        t = str(n.get('type', '')).lower().strip()
        v = str(n.get('open_relation', '')).lower().strip()
        if t == 'main':
            n['open_relation'] = 'open'
        elif t == 'elevator':
            n['open_relation'] = 'door'
        elif t == 'stair':
            n['open_relation'] = 'door'
        elif v not in ('open', 'door'):
            n['open_relation'] = 'door'

    # Derive extra edges: if main ↔ area, and area ↔ child(Entities),
    # add main ↔ child so door generator sees the actual rooms.
    edges_out = list(topo_edges_raw)
    try:
        main_ids = [n["id"] for n in nodes_list if str(n.get("type")).lower() == "main" and n.get("id")]
        area_ids = {n["id"] for n in nodes_list if str(n.get("type")).lower() == "area"}
        poly_ok = {n["id"] for n in nodes_list if n.get("id") and isinstance(n.get("polygon"), list) and len(n.get("polygon")) >= 3}
        # map area -> children (non-area)
        area_children = {}
        for e in topo_edges_raw:
            s = str(e.get("source") or "")
            t = str(e.get("target") or "")
            k = str(e.get("kind") or "").lower() or "adjacent"
            if s in area_ids and t in poly_ok and t not in area_ids:
                area_children.setdefault(s, set()).add((t, k))
            if t in area_ids and s in poly_ok and s not in area_ids:
                area_children.setdefault(t, set()).add((s, k))
        # find main→area links
        derived = set()
        for e in topo_edges_raw:
            s = str(e.get("source") or "")
            t = str(e.get("target") or "")
            k = str(e.get("kind") or "").lower() or "adjacent"
            for main_id, area_id in ((s, t), (t, s)):
                if main_id in main_ids and area_id in area_ids:
                    for child_id, ck in area_children.get(area_id, set()):
                        key = tuple(sorted((main_id, child_id)) + [k])
                        if key in derived:
                            continue
                        edges_out.append({"source": main_id, "target": child_id, "kind": k})
                        derived.add(key)
    except Exception:
        pass

    payload: Dict[str, Any] = {
        "boundary": {"polygon": boundary_poly},
        "nodes": nodes_list,
        "edges": edges_out,
    }

    # Persist to run_dir
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        out_path = run_dir / "floorplan.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        state.portable["floorplan_json"] = str(out_path)
    except Exception as exc:
        print(f"[portable] floorplan: failed to write output: {exc}")

    # Optionally attach into scene artifacts for debugging when artifacts_dir exists
    if state.artifacts_dir:
        try:
            save_scene_snapshot(state.scene, state.artifacts_dir, "20b_portable_floorplan")
        except Exception:
            pass

    return state
