"""Topology-based cut sequencing from MANSION (Apache-2.0).

Only the helpers needed to plan cut rounds are migrated; no geometry execution.
"""

from __future__ import annotations

from ..progress import debug_print as print
import json
import os
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional


def _load_json_safely(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception as exc:  # noqa: BLE001
        print(f"[portable] Failed to read JSON: {path}: {exc}")
    return None


def _build_cut_sequence_from_topology(topo_json: str) -> Optional[Dict[str, Any]]:
    """Plan multi-round cut sequence from a topology graph."""
    topo = _load_json_safely(topo_json)
    if not topo:
        return None

    nodes = topo.get("nodes") or []
    edges = topo.get("edges") or []

    id2n = {str(n.get("id")): n for n in nodes if n.get("id") is not None}
    if not id2n:
        return None

    adj: Dict[str, List[str]] = defaultdict(list)
    for e in edges:
        s = str(e.get("source"))
        t = str(e.get("target"))
        if not s or not t:
            continue
        adj[s].append(t)
        adj[t].append(s)

    main_id = None
    for nid, node in id2n.items():
        if str(node.get("type", "")).lower() == "main":
            main_id = nid
            break
    if not main_id:
        main_id = next(iter(id2n))

    lvl: Dict[str, int] = {main_id: 0}
    parent: Dict[str, str] = {}
    q: deque[str] = deque([main_id])
    while q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in lvl:
                lvl[v] = lvl[u] + 1
                parent[v] = u
                q.append(v)

    if len(lvl) <= 1:
        return {"root": main_id, "rounds": [], "levels": lvl}

    def _is_vertical(nid: str) -> bool:
        t = str(id2n.get(nid, {}).get("type", "")).lower()
        name = str(id2n.get(nid, {}).get("name", "")).lower()
        tokens = [t, name]
        return any(tok and any(k in tok for k in ["vertical", "elevator", "lift", "stair", "stairs", "core"]) for tok in tokens)

    max_depth = max(lvl.values())
    rounds: List[Dict[str, Any]] = []

    def _with_remainder(pid: str, ptype: str, children: List[str]) -> List[str]:
        base = list(children)
        ptype_lower = str(ptype).lower()
        if ptype_lower in ("main", "entity", "entities"):
            if pid not in base:
                base.append(pid)
        return base

    first_children = [cid for cid, lv in lvl.items() if lv == 1 and not _is_vertical(cid)]
    if first_children:
        child_sorted = sorted(_with_remainder(main_id, id2n.get(main_id, {}).get("type", ""), first_children))
        rounds.append({
            "round": len(rounds) + 1,
            "target_room_id": main_id,
            "target_room_type": str(id2n.get(main_id, {}).get("type", "")),
            "children_room_ids": child_sorted,
            "depth": 1,
        })

    for depth in range(2, max_depth + 1):
        by_parent: Dict[str, List[str]] = defaultdict(list)
        for cid, lv in lvl.items():
            if lv != depth or _is_vertical(cid):
                continue
            pid = parent.get(cid)
            if not pid or _is_vertical(pid):
                continue
            by_parent[pid].append(cid)

        for pid, child_ids in sorted(by_parent.items()):
            if not child_ids:
                continue
            ptype = str(id2n.get(pid, {}).get("type", "")).lower()
            if ptype == "area":
                allowed_child_types = ("entities", "entity", "area")
                invalid_children = [
                    cid for cid in child_ids
                    if str(id2n.get(cid, {}).get("type", "")).lower() not in allowed_child_types
                ]
                if invalid_children:
                    try:
                        print(
                            f"[portable-cut] Area node '{pid}' has children not typed as Entities/area: "
                            f"{invalid_children}. These children were ignored in the cut plan. Please check the topology."
                        )
                    except Exception:
                        pass
                child_ids = [
                    cid for cid in child_ids
                    if str(id2n.get(cid, {}).get("type", "")).lower() in allowed_child_types
                ]
                if not child_ids:
                    continue
            if ptype in ("entities", "entity"):
                invalid_area_children = [
                    cid for cid in child_ids
                    if str(id2n.get(cid, {}).get("type", "")).lower() == "area"
                ]
                if invalid_area_children:
                    try:
                        print(
                            f"[portable-cut] Detected area children under Entities node '{pid}': {invalid_area_children}. "
                            f"These area children were ignored in the cut plan due to semantic constraints."
                        )
                    except Exception:
                        pass
                    child_ids = [
                        cid for cid in child_ids
                        if str(id2n.get(cid, {}).get("type", "")).lower() != "area"
                    ]
                    if not child_ids:
                        continue
            child_ids_sorted = sorted(_with_remainder(pid, id2n.get(pid, {}).get("type", ""), child_ids))
            rounds.append({
                "round": len(rounds) + 1,
                "target_room_id": pid,
                "target_room_type": str(id2n.get(pid, {}).get("type", "")),
                "children_room_ids": child_ids_sorted,
                "depth": depth,
            })

    return {"rounds": rounds}
