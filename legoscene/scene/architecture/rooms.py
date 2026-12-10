"""MANSION rooms, compression and per-room wall faces."""
from __future__ import annotations
from ...progress import debug_print as print
import json
import os
from typing import Any, Dict, List, Tuple, Set
from ...pipeline.state import PipelineState
from ...pipeline.io import save_scene_snapshot
Point2 = Tuple[float, float]

def _room_type_from_name(name: str) -> str:
    n = name.lower().replace('_', ' ').strip()
    if n == 'main':
        return 'corridor'
    if 'living' in n:
        return 'living room'
    if 'kitchen' in n:
        return 'kitchen'
    if 'dining' in n:
        return 'dining room'
    if 'bed' in n:
        return 'bedroom'
    if 'study' in n or 'office' in n:
        return 'study room'
    if 'bath' in n or 'wash' in n:
        return 'bathroom'
    if 'laundry' in n:
        return 'laundry'
    if 'elevator' in n:
        return 'elevator'
    if 'stair' in n:
        return 'stair'
    return n or 'room'


def _to_3d_floor_polygon(poly2d: List[Point2]) -> List[Dict[str, float]]:
    return [{"x": float(x), "y": 0, "z": float(z)} for (x, z) in poly2d]


def _fallback_floor_material(room_type):
    return None


def _fallback_wall_material(room_type):
    return None


def _segment_to_points(seg: List[List[float]]) -> List[Dict[str, float]]:
    return [
        {"x": float(seg[0][0]), "y": 0.0, "z": float(seg[0][1])},
        {"x": float(seg[1][0]), "y": 0.0, "z": float(seg[1][1])},
    ]


def _point2_from_any(pt: Any) -> Point2:
    if isinstance(pt, dict):
        return (float(pt.get('x', 0.0)), float(pt.get('z', 0.0)))
    return (float(pt[0]), float(pt[1]))


def _segment_key(a: Any, b: Any) -> Tuple[Point2, Point2]:
    pa = _point2_from_any(a)
    pb = _point2_from_any(b)
    pa = (round(pa[0], 3), round(pa[1], 3))
    pb = (round(pb[0], 3), round(pb[1], 3))
    return tuple(sorted((pa, pb)))


def _edge_direction(a: Point2, b: Point2, bounds: Tuple[float, float, float, float]) -> str:
    minx, maxx, minz, maxz = bounds
    if abs(a[0] - b[0]) < 1e-6:  # vertical edge
        if abs(a[0] - minx) < 1e-6 and abs(b[0] - minx) < 1e-6:
            return 'west'
        if abs(a[0] - maxx) < 1e-6 and abs(b[0] - maxx) < 1e-6:
            return 'east'
        return 'east' if b[1] > a[1] else 'west'
    else:  # horizontal edge
        if abs(a[1] - maxz) < 1e-6 and abs(b[1] - maxz) < 1e-6:
            return 'north'
        if abs(a[1] - minz) < 1e-6 and abs(b[1] - minz) < 1e-6:
            return 'south'
        return 'north' if b[0] > a[0] else 'south'


def _wall_polygon_3d(a: Point2, b: Point2, height: float) -> List[Dict[str, float]]:
    return [
        {"x": a[0], "y": height, "z": a[1]},
        {"x": b[0], "y": height, "z": b[1]},
        {"x": b[0], "y": 0.0, "z": b[1]},
        {"x": a[0], "y": 0.0, "z": a[1]},
    ]


def generaterooms(state: PipelineState) -> PipelineState:
    """Build scene['rooms'] from floorplan.json and select real materials.

    Inputs:
      - state.portable['floorplan_json'] (from portable_build_floorplan)
      - mansion resources (for material selection)

    Outputs:
      - state.scene['rooms'] fully populated per Mansion schema
      - state.scene portable metadata: portable_main_id, portable_exterior_info, portable_main_polygon
    """
    import json
    import os
    from pathlib import Path

    # The asset-free provider is initialized by the per-floor graph.
    mansion = state.resources.mansion

    fp_path = state.portable.get('floorplan_json')
    if not fp_path or not os.path.exists(fp_path):
        raise FileNotFoundError("floorplan.json not found; run portable_build_floorplan first")

    with open(fp_path, 'r', encoding='utf-8') as f:
        fp = json.load(f)

    boundary_poly = (fp.get('boundary') or {}).get('polygon') or []
    topo_nodes = fp.get('nodes') or []
    topo_edges = fp.get('edges') or []
    if not topo_nodes:
        raise RuntimeError('floorplan.json has no nodes')

    # Start from empty scene to ensure schema
    scene = mansion.get_empty_scene()
    scene = mansion.empty_house(scene)
    scene['query'] = state.config.query.replace('_', ' ')
    # Add floor number if available
    if isinstance(state.portable, dict) and 'current_floor' in state.portable:
        scene['portable_floor_number'] = int(state.portable['current_floor'])

    # Build rooms and collect designs for material selection
    rooms_out: List[Dict[str, Any]] = []
    designs: List[str] = []

    def _room_type(node_id: str, ntype: str) -> str:
        # Priority 1: Use node type if it's a complete description (not just a keyword)
        t = (ntype or '').strip()
        if t:
            t_lower = t.lower().strip()
            # Special cases that should be normalized
            if t_lower in ('stair', 'elevator'):
                return t_lower
            if t_lower == 'main':
                return 'corridor'
            # If type contains multiple words or is descriptive, use it directly
            # (preserves LLM-generated detailed types like "large meeting room")
            if ' ' in t or len(t) > 10:
                return t
            # Single word types might need normalization, fall through to name-based inference
        # Priority 2: Infer from node_id (fallback)
        return _room_type_from_name(node_id)

    for n in topo_nodes:
        rid = str(n.get('id') or '').strip()
        if not rid:
            continue
        poly = n.get('polygon') or []
        if not isinstance(poly, list) or len(poly) < 3:
            continue
        poly2 = [(float(p[0]), float(p[1])) for p in poly]
        floor_poly3d = _to_3d_floor_polygon(poly2)
        xs = [p[0] for p in poly2]
        zs = [p[1] for p in poly2]
        minx, maxx = min(xs), max(xs)
        minz, maxz = min(zs), max(zs)
        bbox = [[minx, minz], [minx, maxz], [maxx, maxz], [maxx, minz]]

        floor_design = str(n.get('floor_material') or '').strip() or state.config.portable_default_floor_design
        wall_design = str(n.get('wall_material') or '').strip() or state.config.portable_default_wall_design
        open_relation = str(n.get('open_relation') or '').lower().strip() or 'door'
        # normalize to lowercase for selector consistency
        floor_design_l = floor_design.lower().strip()
        wall_design_l = wall_design.lower().strip()
        if floor_design_l:
            designs.append(floor_design_l)
        if wall_design_l:
            designs.append(wall_design_l)

        room = {
            'id': rid,
            'roomType': _room_type(rid, str(n.get('type') or '')),
            # Use true polygon for both vertices/full_vertices so downstream placement
            # logic sees the actual room shape instead of its bounding box.
            'vertices': [[x, z] for (x, z) in poly2],
            'full_vertices': [[x, z] for (x, z) in poly2],
            'floorPolygon': floor_poly3d,
            'floor_design': floor_design_l,
            'wall_design': wall_design_l,
            'ceilings': [],
            'children': [],
            'layer': 'Procedural0',
            'portable_source_id': rid,
            'portable_open_relation': open_relation,
            # placeholder materials; will be filled after selection
            'floorMaterial': {'name': _fallback_floor_material(_room_type(rid, str(n.get('type') or '')))},
            'wallMaterial': {'name': _fallback_wall_material(_room_type(rid, str(n.get('type') or '')))},
        }
        rooms_out.append(room)

    # Material selection
    if designs:
        try:
            design2material = mansion.floor_generator.select_materials(designs, topk=5)
        except Exception:
            design2material = {}
        for room in rooms_out:
            fd = room.get('floor_design')
            wd = room.get('wall_design')
            if fd in design2material:
                room['floorMaterial'] = dict(design2material[fd])
            if wd in design2material:
                room['wallMaterial'] = dict(design2material[wd])

    # Populate scene
    scene['rooms'] = rooms_out
    scene['doors'] = []
    scene['windows'] = []
    # Prefer explicit overrides from config/portable; fallback to existing scene height or default
    floor_height = None
    try:
        if state.config.portable_floor_height is not None:
            floor_height = float(state.config.portable_floor_height)
    except Exception:
        floor_height = None
    if floor_height is None:
        try:
            floor_height = float(state.portable.get('floor_height')) if isinstance(state.portable, dict) else None
        except Exception:
            floor_height = None
    existing_height = scene.get('wall_height')
    try:
        existing_height = float(existing_height) if existing_height is not None else None
    except Exception:
        existing_height = None
    scene['wall_height'] = float(floor_height or existing_height or 2.7)

    # no portable_main_id / exterior / agent metadata in this simplified flow

    state.scene = scene
    # attach floorplan edges for downstream (door-generator) filtering
    try:
        if topo_edges:
            scene_edges = []
            for e in topo_edges:
                s = str(e.get('source') or '').strip()
                t = str(e.get('target') or '').strip()
                k = str(e.get('kind') or '').lower().strip()
                if s and t:
                    scene_edges.append({'source': s, 'target': t, 'kind': k})
            state.scene['portable_floorplan_edges'] = scene_edges
    except Exception:
        pass
    if state.artifacts_dir:
        try:
            save_scene_snapshot(state.scene, state.artifacts_dir, '20_rooms')
        except Exception:
            pass
    return state


def portable_compress_geometry(state: PipelineState) -> PipelineState:
    """Compress rooms' full_vertices and floorPolygon to avoid 1m fragmentation.

    - Removes consecutive colinear points (axis-aligned) from room polygons
    - Recomputes floorPolygon (3D) from compressed vertices
    - Keeps room 'vertices' in sync with the actual polygon (no bbox fallback)
    """
    import math
    rooms = state.scene.get('rooms') or []

    def _compress_axis_aligned_pts(pts2d):
        if not isinstance(pts2d, list) or len(pts2d) < 2:
            return pts2d or []
        pts = [(float(p[0]), float(p[1])) for p in pts2d]
        cleaned = []
        for p in pts:
            if not cleaned or p != cleaned[-1]:
                cleaned.append(p)
        if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
            cleaned.pop()
        if len(cleaned) < 2:
            return cleaned
        out = []
        n = len(cleaned)
        for i in range(n):
            prev = cleaned[(i - 1) % n]
            cur = cleaned[i]
            nxt = cleaned[(i + 1) % n]
            if (prev[0] == cur[0] == nxt[0]) or (prev[1] == cur[1] == nxt[1]):
                continue
            out.append(cur)
        if len(out) < 2:
            out = cleaned
        return out

    changed = False
    for room in rooms:
        fv = room.get('full_vertices') or []
        if fv:
            comp = _compress_axis_aligned_pts(fv)
            if comp and comp != fv:
                room['full_vertices'] = [[x, z] for (x, z) in comp]
                room['vertices'] = [[x, z] for (x, z) in comp]
                # floor polygon 3D
                room['floorPolygon'] = _to_3d_floor_polygon(comp)
                changed = True
        else:
            # Try compress floorPolygon if full_vertices missing
            fp = room.get('floorPolygon') or []
            if fp:
                pts = [(float(p.get('x', 0.0)), float(p.get('z', 0.0))) for p in fp]
                comp = _compress_axis_aligned_pts(pts)
                if comp and comp != pts:
                    room['floorPolygon'] = _to_3d_floor_polygon(comp)
                    room['vertices'] = [[x, z] for (x, z) in comp]
                    changed = True

    if changed:
        state.scene['rooms'] = rooms
        if state.artifacts_dir:
            try:
                save_scene_snapshot(state.scene, state.artifacts_dir, '20c_compress')
            except Exception:
                pass
    return state


def generatewalls(state: PipelineState) -> PipelineState:
    """Generate walls from scene['rooms'] and rebuild connections.

    - Builds interior walls from each room's full_vertices
    - Ensures exterior walls from boundary info if available
    - Recomputes connected_rooms for all interior walls
    - Populates adjacency pairs for downstream usage
    """
    import json
    import os
    from shapely.geometry import Polygon as _SPoly, LineString as _SLine

    scene = state.scene
    rooms = scene.get('rooms') or []
    scene.setdefault('open_walls', {'segments': [], 'openWallBoxes': []})

    # Load floorplan for boundary + node attributes
    fp_path = state.portable.get('floorplan_json')
    boundary_poly = []
    node_open: Dict[str, str] = {}
    if fp_path and os.path.exists(fp_path):
        try:
            with open(fp_path, 'r', encoding='utf-8') as f:
                fp = json.load(f)
            boundary_poly = (fp.get('boundary') or {}).get('polygon') or []
            for n in fp.get('nodes') or []:
                rid = str(n.get('id') or '').strip()
                if rid:
                    node_open[rid] = str(n.get('open_relation') or 'unknown').lower()
        except Exception as exc:
            print(f"[portable] walls: failed reading floorplan: {exc}")

    room_source_map: Dict[str, str] = {}
    room_open_attr: Dict[str, str] = {}
    for r in rooms:
        rid = str(r.get('id') or '').strip()
        src = str(r.get('portable_source_id') or '').strip()
        rel = str(r.get('portable_open_relation') or '').lower().strip()
        if rid:
            room_source_map[rid] = src or rid
            if rel:
                room_open_attr[rid] = rel
        if src and rel:
            room_open_attr[src] = rel

    def _strip_numeric_suffix(name: str) -> str:
        if not name:
            return name
        if '_' in name:
            base, suffix = name.rsplit('_', 1)
            if suffix.isdigit():
                return base
        return name

    def _room_relation(rid: str) -> str:
        candidates = [rid]
        src = room_source_map.get(rid)
        if src and src not in candidates:
            candidates.append(src)
        base = _strip_numeric_suffix(rid)
        if base not in candidates:
            candidates.append(base)
        for cand in candidates:
            if not cand:
                continue
            rel = room_open_attr.get(cand)
            if rel:
                return rel
            rel = node_open.get(cand)
            if rel:
                return rel
        return 'unknown'

    # Helper: map room id -> polygon and bounds
    room_poly: Dict[str, List[List[float]]] = {}
    room_bounds: Dict[str, tuple] = {}
    for r in rooms:
        rid = r.get('id')
        poly = r.get('full_vertices') or []
        if not isinstance(poly, list) or len(poly) < 2:
            continue
        room_poly[rid] = [[float(p[0]), float(p[1])] for p in poly]
        xs = [p[0] for p in room_poly[rid]]
        zs = [p[1] for p in room_poly[rid]]
        room_bounds[rid] = (min(xs), max(xs), min(zs), max(zs))

    walls: List[Dict[str, Any]] = []

    wall_height = float(scene.get('wall_height', 2.7) or 2.7)

    def _add_wall_for_segment(owner_id: str, a: Point2, b: Point2, direction_hint: str | None = None, connect_exterior: bool = False, mat_name: str | None = None):
        if a == b:
            return
        width = float(((a[0]-b[0])**2 + (a[1]-b[1])**2) ** 0.5)
        if width <= 1e-6:
            return
        
        # Check if a wall with the same segment already exists (avoid duplicates)
        seg = [[a[0], a[1]], [b[0], b[1]]]
        seg_key = _segment_key(a, b)
        for existing_wall in walls:
            existing_seg = existing_wall.get('segment')
            if isinstance(existing_seg, list) and len(existing_seg) >= 2:
                existing_key = _segment_key(existing_seg[0], existing_seg[1])
                if existing_key == seg_key and existing_wall.get('roomId') == owner_id:
                    # Wall already exists, skip adding duplicate
                    return
        
        bounds = room_bounds.get(owner_id)
        direction = direction_hint
        if direction is None and bounds is not None:
            direction = _edge_direction(a, b, bounds)
        line_points = _segment_to_points(seg)
        mid = len([w for w in walls if w.get('roomId') == owner_id])
        wid = f"wall|{owner_id}|{'outer' if connect_exterior else 'interior'}|{mid}"
        wall = {
            'id': wid,
            'roomId': owner_id,
            'material': {'name': mat_name or (r.get('wallMaterial', {}) or {}).get('name') if (r := next((x for x in rooms if x.get('id') == owner_id), None)) else _fallback_wall_material('room')},
            'polygon': _wall_polygon_3d(a, b, wall_height),
            'connected_rooms': [],
            'width': width,
            'height': wall_height,
            'direction': direction or 'edge',
            'segment': seg,
        }
        if connect_exterior:
            wall['connect_exterior'] = f"{wid}|exterior"
        walls.append(wall)
        if connect_exterior:
            # create exterior counterpart
            ext = {
                'id': f"{wid}|exterior",
                'roomId': owner_id,
                'material': {'name': mat_name or (r.get('wallMaterial', {}) or {}).get('name') if (r := next((x for x in rooms if x.get('id') == owner_id), None)) else _fallback_wall_material('room')},
                'polygon': _wall_polygon_3d(b, a, wall_height),
                'connected_rooms': [],
                'width': width,
                'height': wall_height,
                'direction': direction or 'edge',
                'segment': [[b[0], b[1]], [a[0], a[1]]],
            }
            walls.append(ext)

    # 1) Exterior walls strictly from boundary polygon (tolerant subset match)
    if isinstance(boundary_poly, list) and len(boundary_poly) >= 3:
        bpoly2 = [(float(p[0]), float(p[1])) for p in boundary_poly]
        bxs = [p[0] for p in bpoly2]
        bzs = [p[1] for p in bpoly2]
        bbounds = (min(bxs), max(bxs), min(bzs), max(bzs))
        # prebuild boundary segments as lines
        from shapely.geometry import LineString as _SLine
        bsegs = []
        for i in range(len(bpoly2)):
            a = bpoly2[i]; b = bpoly2[(i + 1) % len(bpoly2)]
            if a == b:
                continue
            try:
                bsegs.append(_SLine([a, b]))
            except Exception:
                pass
        for rid, poly in room_poly.items():
            for j in range(len(poly)):
                p0 = tuple(poly[j]); p1 = tuple(poly[(j + 1) % len(poly)])
                if p0 == p1:
                    continue
                try:
                    rseg = _SLine([p0, p1])
                except Exception:
                    continue
                rlen = float(rseg.length)
                if rlen <= 1e-6:
                    continue
                # find a boundary segment that fully covers this room edge (within tolerance)
                for bseg in bsegs:
                    inter = rseg.intersection(bseg)
                    if inter.is_empty:
                        continue
                    try:
                        ilen = float(inter.length)
                    except Exception:
                        ilen = 0.0
                    if ilen >= rlen - 1e-6:
                        a = (float(p0[0]), float(p0[1])); b = (float(p1[0]), float(p1[1]))
                        _add_wall_for_segment(rid, a, b, direction_hint=_edge_direction(a, b, room_bounds.get(rid, bbounds)), connect_exterior=True)
                        break

        # 1b) Boundary gap fill: ensure every boundary segment is covered by an exterior wall
        try:
            # choose an owner for gap-fill segments: prefer corridor, else the largest room by bbox area
            def _owner_room_id() -> str:
                corr = [r for r in rooms if str(r.get('roomType','')).lower().strip() == 'corridor']
                if corr:
                    return corr[0].get('id')
                # fallback largest bbox area
                def _bbox_area(r):
                    verts = r.get('vertices') or []
                    if len(verts) >= 2:
                        xs = [v[0] for v in verts]; zs=[v[1] for v in verts]
                        return (max(xs)-min(xs)) * (max(zs)-min(zs))
                    fp = r.get('floorPolygon') or []
                    if fp:
                        xs=[p.get('x',0.0) for p in fp]; zs=[p.get('z',0.0) for p in fp]
                        return (max(xs)-min(xs)) * (max(zs)-min(zs))
                    return 0.0
                rooms_sorted = sorted([r for r in rooms if r.get('id')], key=_bbox_area, reverse=True)
                return (rooms_sorted[0].get('id') if rooms_sorted else (rooms[0].get('id') if rooms else 'main'))

            owner_for_gap = _owner_room_id()
            # collect existing exterior coverage lines for union
            ext_lines = []
            for w in walls:
                # use the interior copy that has connect_exterior flag as the canonical coverage source
                if w.get('connect_exterior') and isinstance(w.get('segment'), list) and len(w['segment']) >= 2:
                    try:
                        ext_lines.append(_SLine([tuple(w['segment'][0]), tuple(w['segment'][1])]))
                    except Exception:
                        pass
            created = 0
            for bseg in bsegs:
                if bseg.length <= 1e-6:
                    continue
                covered_parts = []
                for ln in ext_lines:
                    inter = bseg.intersection(ln)
                    if inter.is_empty:
                        continue
                    if isinstance(inter, _SLine):
                        covered_parts.append(inter)
                    else:
                        try:
                            for g in inter.geoms:
                                if isinstance(g, _SLine) and g.length > 1e-6:
                                    covered_parts.append(g)
                        except Exception:
                            pass
                if covered_parts:
                    from shapely.ops import unary_union as _uunion
                    covered_union = _uunion(covered_parts)
                    remain = bseg.difference(covered_union)
                else:
                    remain = bseg
                # turn remain into list of segments
                remains = []
                if remain.is_empty:
                    remains = []
                elif isinstance(remain, _SLine):
                    remains = [remain]
                else:
                    try:
                        remains = [g for g in remain.geoms if isinstance(g, _SLine)]
                    except Exception:
                        remains = []
                for rseg in remains:
                    if rseg.length < 1e-3:
                        continue
                    coords = list(rseg.coords)
                    a = (float(coords[0][0]), float(coords[0][1]))
                    b = (float(coords[-1][0]), float(coords[-1][1]))
                    # use room bounds of owner if present, else boundary bounds
                    ob = room_bounds.get(owner_for_gap, bbounds)
                    _add_wall_for_segment(owner_for_gap, a, b, direction_hint=_edge_direction(a, b, ob), connect_exterior=True)
                    created += 1
            if created:
                print(f"[portable] boundary gap-fill created {created} exterior wall segments under '{owner_for_gap}'")
        except Exception as exc:
            print(f"[portable] boundary gap-fill failed: {exc}")

    # 2) Interior walls between touching rooms based on open_relation (skip if both 'open')
    room_ids = list(room_poly.keys())
    auto_open_pairs: Set[Tuple[str, str]] = set()
    for i in range(len(room_ids)):
        ra = room_ids[i]
        poly_a = _SPoly(room_poly[ra]) if len(room_poly[ra]) >= 3 else None
        if poly_a is None:
            continue
        for j in range(i + 1, len(room_ids)):
            rb = room_ids[j]
            rel_a = _room_relation(ra)
            rel_b = _room_relation(rb)
            poly_b = _SPoly(room_poly[rb]) if len(room_poly[rb]) >= 3 else None
            if poly_b is None:
                continue
            inter = poly_a.boundary.intersection(poly_b.boundary)
            segments = []
            if inter.is_empty:
                continue
            if isinstance(inter, _SLine):
                segments = [inter]
            else:
                try:
                    # MultiLineString: iterate
                    segments = [g for g in inter.geoms if isinstance(g, _SLine)]
                except Exception:
                    segments = []
            if not segments:
                continue
            added_segment = False
            for seg in segments:
                if seg.length < 1.0:  # allow >= 1.0m contacts
                    continue
                coords = list(seg.coords)
                a = (float(coords[0][0]), float(coords[0][1]))
                b = (float(coords[-1][0]), float(coords[-1][1]))
                _add_wall_for_segment(ra, a, b, direction_hint=_edge_direction(a, b, room_bounds.get(ra, room_bounds.get(ra, (0,0,0,0)))))
                _add_wall_for_segment(rb, b, a, direction_hint=_edge_direction(b, a, room_bounds.get(rb, room_bounds.get(rb, (0,0,0,0)))))
                added_segment = True
            if added_segment and rel_a == 'open' and rel_b == 'open':
                auto_open_pairs.add(tuple(sorted((ra, rb))))

    # 3) Compute connected_rooms: any two interior walls overlapping >= 1
    try:
        interior_indices = [idx for idx, w in enumerate(walls) if not str(w.get('id', '')).endswith('|exterior')]
        line_map: Dict[int, _SLine] = {}
        for idx in interior_indices:
            seg = walls[idx].get('segment')
            if isinstance(seg, list) and len(seg) >= 2:
                try:
                    ln = _SLine(seg)
                except Exception:
                    continue
                if ln.length > 1e-6:
                    line_map[idx] = ln
        for idx in interior_indices:
            walls[idx]['connected_rooms'] = []
        for i, idx_a in enumerate(interior_indices):
            for idx_b in interior_indices[i+1:]:
                wa = walls[idx_a]; wb = walls[idx_b]
                ra = wa.get('roomId'); rb = wb.get('roomId')
                if not ra or not rb or ra == rb:
                    continue
                la = line_map.get(idx_a); lb = line_map.get(idx_b)
                if la is None or lb is None:
                    continue
                inter = la.intersection(lb)
                if inter.is_empty:
                    continue
                if isinstance(inter, _SLine):
                    segs = [inter]
                else:
                    try:
                        segs = [g for g in inter.geoms if isinstance(g, _SLine)]
                    except Exception:
                        segs = []
                if not segs:
                    continue
                best = max(segs, key=lambda s: s.length)
                if best.length < 1.0:
                    continue
                coords = list(best.coords)
                # Swap endpoints to fix door segment direction
                inter_seg = [
                    {"x": float(coords[-1][0]), "y": 0.0, "z": float(coords[-1][1])},
                    {"x": float(coords[0][0]), "y": 0.0, "z": float(coords[0][1])},
                ]
                def _lp(seg):
                    return [
                        {"x": float(seg[0][0]), "y": 0.0, "z": float(seg[0][1])},
                        {"x": float(seg[1][0]), "y": 0.0, "z": float(seg[1][1])},
                    ]
                wa['connected_rooms'].append({'roomId': rb, 'wallId': wb.get('id'), 'intersection': inter_seg, 'line0': _lp(wa.get('segment')), 'line1': _lp(wb.get('segment'))})
                wb['connected_rooms'].append({'roomId': ra, 'wallId': wa.get('id'), 'intersection': inter_seg, 'line0': _lp(wb.get('segment')), 'line1': _lp(wa.get('segment'))})
    except Exception as exc:
        print(f"[portable] compute connected_rooms failed: {exc}")

    # Deduplicate connected_rooms per wall (can happen when polygons fully overlap)
    for wall in walls:
        conns = wall.get('connected_rooms') or []
        if not conns:
            continue
        seen = set()
        uniq = []
        for c in conns:
            rid = c.get('roomId')
            wid = c.get('wallId')
            inter = c.get('intersection') or []
            inter_key = tuple((float(p.get('x', 0.0)), float(p.get('z', 0.0))) for p in inter)
            key = (rid, wid, inter_key)
            if key in seen:
                continue
            seen.add(key)
            uniq.append(c)
        if len(uniq) != len(conns):
            wall['connected_rooms'] = uniq

    # Apply open relations by removing walls between open-open rooms
    if auto_open_pairs:
        mansion = state.resources.mansion
        if mansion is None:
            raise RuntimeError("Mansion resources not bootstrapped before generatewalls")
        try:
            walls, open_walls = mansion.wall_generator.update_walls(
                walls,
                list(auto_open_pairs),
            )
            scene['open_walls'] = open_walls
            scene['open_room_pairs'] = [list(pair) for pair in auto_open_pairs]
            scene['portable_lock_open_walls'] = True
        except Exception as exc:
            print(f"[portable] failed to remove open walls: {exc}")
            scene.setdefault('open_walls', {'segments': [], 'openWallBoxes': []})
            scene.setdefault('open_room_pairs', [])
    else:
        scene.setdefault('open_walls', {'segments': [], 'openWallBoxes': []})
        scene.setdefault('open_room_pairs', [])
        scene.pop('portable_lock_open_walls', None)

    scene['walls'] = walls

    # Populate adjacency for downstream usage
    try:
        adj_items = _compute_adjacency(scene)
        scene['room_pairs'] = [list(item['rooms']) for item in adj_items]
    except Exception:
        scene.setdefault('room_pairs', [])

    if state.artifacts_dir:
        try:
            save_scene_snapshot(state.scene, state.artifacts_dir, '21_walls')
        except Exception:
            pass
    return state


def _compute_adjacency(scene: Dict[str, Any]) -> List[Dict[str, Any]]:
    adjacency: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for wall in scene.get('walls', []):
        room_a = wall.get('roomId')
        for conn in wall.get('connected_rooms', []) or []:
            room_b = conn.get('roomId')
            if not room_a or not room_b:
                continue
            pair = tuple(sorted((room_a, room_b)))
            seg = conn.get('intersection') or conn.get('line0') or conn.get('line1')
            length = 0.0
            if isinstance(seg, list) and len(seg) >= 2:
                p0, p1 = seg[0], seg[1]
                length = ((p0.get('x', 0) - p1.get('x', 0)) ** 2 + (p0.get('z', 0) - p1.get('z', 0)) ** 2) ** 0.5
            info = adjacency.setdefault(pair, {'rooms': pair, 'segments': [], 'approx_length': 0.0})
            if isinstance(seg, list):
                info['segments'].append(seg)
            info['approx_length'] = max(info['approx_length'], length)
    return list(adjacency.values())
