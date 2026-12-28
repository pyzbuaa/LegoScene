"""Sample endpoints on the actual supported XYZ graph, with no room or object files."""
import itertools
from collections import Counter

import numpy as np
from scipy.sparse.csgraph import connected_components


def endpoint_pairs(kind, levels, floor_nodes, positions, graph, clearance, rng, *, limit, max_path_m):
    """Yield distinct directed pairs. Sample only within a connected component.

    For flat tasks connectivity is recomputed in the floor subgraph, so a
    second floor cannot be used as a shortcut between disconnected rooms.
    """
    if kind not in {"flat", "upstairs", "downstairs"}:
        raise ValueError("Expected a flat or cross-floor task")
    _, labels = connected_components(graph)
    groups = {}
    for floor, ids in floor_nodes.items():
        if not len(ids):
            continue
        component = connected_components(graph[ids][:, ids])[1] if kind == "flat" else labels[ids]
        for label in np.unique(component):
            nodes = ids[component == label]
            if kind == "flat" and len(nodes) < 2:
                continue
            # Favour room for spawning and braking, without changing any edge
            # weight or excluding narrow interiors from the path search.
            interior = nodes[clearance[nodes] >= .20]
            groups[floor, int(label)] = (nodes, interior)
    choices = []
    for (a, label), (b, other) in itertools.product(groups, repeat=2):
        if label != other:
            continue
        if ((kind == "flat" and a == b) or (kind == "upstairs" and levels[a] < levels[b])
                or (kind == "downstairs" and levels[a] > levels[b])):
            choices.append((a, b, label))
    if not choices:
        return
    seen = set()
    for attempt in range(limit * 8):
        a, b, label = choices[rng.randint(len(choices))]
        def pick(floor):
            nodes, interior = groups[floor, label]
            pool = interior if len(interior) > 1 and attempt % 5 != 4 else nodes
            return int(pool[rng.randint(len(pool))])
        start, goal = pick(a), pick(b)
        if (start == goal or (start, goal) in seen
                or np.linalg.norm(positions[start] - positions[goal]) > max_path_m + 1e-8):
            continue
        seen.add((start, goal))
        yield dict(start=start, goal=goal, start_floor=a, goal_floor=b)
        if len(seen) >= limit:
            return


def collect_pairs(config, episodes, candidates, make_episode):
    """Round-robin task types so a long list of flat pairs cannot starve stairs."""
    requested = config.max_episodes or len(config.task_types) * config.episodes_per_target
    failures = {kind: Counter() for kind in config.task_types}
    counts, attempts = Counter(), Counter()
    limit = max(51, requested * 12)
    streams = {kind: iter(candidates(kind, limit)) for kind in config.task_types}
    while streams and len(episodes) < requested:
        for kind in list(streams):
            while attempts[kind] < limit:
                pair = next(streams[kind], None)
                if pair is None:
                    break
                attempts[kind] += 1
                try:
                    episode = make_episode(kind, pair)
                except ValueError as error:
                    failures[kind][str(error)[:180]] += 1
                    continue
                episodes.append(episode)
                counts[kind] += 1
                print(f"[Sampling] {kind} accepted {counts[kind]} after {attempts[kind]} pairs", flush=True)
                break
            if attempts[kind] == limit or pair is None:
                del streams[kind]
            if len(episodes) >= requested:
                break
    outcomes = [dict(task=kind, attempts=attempts[kind], episodes=counts[kind],
                     planning_failures=dict(failures[kind])) for kind in config.task_types]
    return requested, outcomes, sum(failures.values(), Counter())


def sample_profiles(navigation, output, per_task=1, seed=1025):
    """Plan only the task types supported by the standing Go2 controller."""
    from pathlib import Path
    from .io import read, write
    from .pipeline import load_map
    from .surface_pipeline import PLANNER, sample_surface

    if per_task < 1 or not 0 <= seed < 2**32:
        raise ValueError("Use a positive per-task count and a uint32 seed")
    nav = load_map(navigation)
    if nav[1]["planner"] != PLANNER:
        raise ValueError("Expected a collision-checked XYZ support map")
    base = Path(output).resolve()
    base.mkdir(parents=True, exist_ok=False)
    report = {"seed": seed, "per_task": per_task, "tasks": {}, "robot_traversal_verified": False,
              "minimum_headroom_m": nav[1].get("minimum_headroom_m"),
              "support_graph_sha256": nav[1]["output_sha256"]["support_graph.npz"]}
    kinds = ("flat", "upstairs", "downstairs")
    for kind in kinds:
        cfg = base / (kind + ".json")
        write(cfg, dict(seed=seed, task_types=[kind], endpoint_mode="support",
                        max_episodes=per_task, max_path_m=60.))
        tasks = base / kind
        try:
            result = sample_surface(*nav, tasks, cfg)
        except ValueError:
            # Empty maps and fully rejected pairs are recorded explicitly.
            # Never hide scene, configuration or integrity errors.
            if not (tasks / "sampling_report.json").is_file():
                raise
            result = read(tasks / "sampling_report.json")
            if result["accepted_episodes"]:
                raise
        report["tasks"][kind] = {"directory": str(tasks), "accepted": result["accepted_episodes"],
                                 "report_identity": result["identity"]}
        report["complete"] = (len(report["tasks"]) == len(kinds) and
                              all(row["accepted"] == per_task for row in report["tasks"].values()))
        write(base / "suite.json", report)
    if not report["complete"]:
        raise ValueError(f"Not all task quotas were met. See {base / 'suite.json'}")
    return report
