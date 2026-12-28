"""Build and sample a single XYZ graph across all supported terrain in a USD scene."""
import math
import random
from types import SimpleNamespace
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .support_planner import plan_on_support, plan_shortest_on_support
from .support_sampling import SamplingConfig, support_scene_candidates
from ..locomotion.build_corridor import certify, collision_geometry, prism
from ..locomotion.corridor import scene_layers
from ..locomotion.environment_control import (DEFAULT_MARGIN_M, DEFAULT_STAIR_EDGE_MARGIN_M,
                                               LEVEL_TOLERANCE_M, SupportedFootprints)
from ..locomotion.paths import resolve_locomotion
from ..locomotion.run import validate_route
from .environment import EnvironmentBuilder, composition_digest, route_digest
from .geometry import certify_overhead_passage
from .io import file_hash, read, safe_id, seal, verify_files, write, write_lines
from .pipeline import MAP_SCHEMA, TASK_SCHEMA, configured_path
from .surface_graph import (MIN_TURN_SPACE_M, ROOT_BAND_M, BodyEnvelope, Obstacles,
                            Supports, make_graph, weighted_graph)
from .surface_goals import SightLines, goal_viewpoint
from .map_sampling import collect_pairs, endpoint_pairs
from .profile_sampling import ProfileEndpoints, stair_context, check_landing_exit
from .passage_sampling import passage_candidates


PLANNER = "usd_xyz_support_graph"
GO2_STANDING_CAMERA_HEIGHT_M = .80


def build_surface(config_path, output, config):
    from pxr import Usd, UsdGeom

    scene = configured_path(config_path, config["scene_usd"])
    stage = Usd.Stage.Open(str(scene))
    if not stage or UsdGeom.GetStageUpAxis(stage) != "Z" or not math.isclose(
            UsdGeom.GetStageMetersPerUnit(stage), 1.):
        raise ValueError("An existing meter-scale, Z-up USD scene is required")
    levels = config["levels"]
    indices = [item["floor_index"] for item in levels]
    elevations = [float(item["ground_elevation_m"]) for item in levels]
    if (not indices or any(type(i) is not int for i in indices)
            or len(set(indices)) != len(indices) or not np.isfinite(elevations).all()
            or np.any(np.diff(sorted(elevations)) <= .05)):
        raise ValueError("Declare unique floor indices and distinct, finite endpoint elevations")
    settings = config.get("planning", {})
    envelope = BodyEnvelope(**settings.get("body_envelope", {}))
    edge_margin = float(settings.get("environment_margin_m", DEFAULT_MARGIN_M))
    if not math.isfinite(edge_margin) or not 0 <= edge_margin <= .20:
        raise ValueError("Environment edge margin must be between 0 and 20 cm")
    stair_margin = float(settings.get("stair_edge_margin_m", max(edge_margin, DEFAULT_STAIR_EDGE_MARGIN_M)))
    if not edge_margin <= stair_margin <= .20:
        raise ValueError("Stair edge margin must be at least the base margin and at most 20 cm")
    spacing, step, grade = (float(settings.get(key, default)) for key, default in (
        ("spacing_m", .14), ("max_step_m", .06), ("max_grade", .32)))
    if not .04 <= spacing <= .35 or not 0. < step <= .15 or not 0. < grade <= .65:
        raise ValueError("Invalid support sampling resolution, step height or ramp grade")
    survey_height = float(settings.get("environment_survey_height_m", 4.))
    if not step < survey_height < math.inf:
        raise ValueError("Invalid environment survey height")
    patterns = config["walkable_prim_patterns"]
    if not isinstance(patterns, list) or not patterns or not all(isinstance(p, str) for p in patterns):
        raise ValueError("Supply at least one walkable USD prim path pattern")
    inputs = {str(config_path): file_hash(config_path), **dict(scene_layers(scene))}
    minimum_headroom = settings.get("minimum_headroom_m")
    passage_execution = None
    if settings.get("passage_execution_config"):
        profile = configured_path(config_path, settings["passage_execution_config"])
        inputs[str(profile)] = file_hash(profile)
        cfg = read(profile)
        if not cfg["locomotion"].get("wtw_profile") or config["locomotion"].get("wtw_profile"):
            raise ValueError("A shared map needs a standing policy and a separate WTW passage controller")
        passage_execution = {"locomotion": resolve_locomotion(cfg["locomotion"], profile),
                             "body_envelope": asdict(BodyEnvelope(**cfg["planning"]["body_envelope"]))}
    semantic_files = [str(configured_path(config_path, path))
                      for path in config.get("semantic_scene_files", [])]
    assets = (str(configured_path(config_path, config["semantic_assets"]))
              if config.get("semantic_assets") else None)
    for path in semantic_files + ([assets] if assets else []):
        inputs[path] = file_hash(path)
    output.mkdir(parents=True, exist_ok=False)
    if not stage.GetPrimAtPath("/World/RaycastMesh"):
        from scripts.prepare_navigation_physics import prepare
        scene = prepare(scene, output / "prepared_scene")
        inputs.update(dict(scene_layers(scene)))
    objects, _ = collision_geometry(scene)
    supports = Supports(objects, patterns, grade)
    planning_obstacles = Obstacles(objects, envelope, minimum_headroom_m=minimum_headroom)
    support_boundary = SupportedFootprints.from_supports(supports, step)
    points, edges = make_graph(supports, planning_obstacles, spacing, step, grade,
                              support_boundary=support_boundary, edge_margin=edge_margin)
    graph, _ = weighted_graph(points, edges, spacing)
    component_count, labels = connected_components(graph)
    np.savez_compressed(output / "support_graph.npz", points=points, edges=edges)
    metadata = seal({
        "schema_version": MAP_SCHEMA, "planner": PLANNER, "scene_id": safe_id(config["scene_id"]),
        "scene_usd": str(scene), "levels": levels,
        "locomotion": resolve_locomotion(config["locomotion"], config_path),
        "representation": "XYZ support samples and swept planning-clearance edges",
        "minimum_headroom_m": minimum_headroom, "passage_execution": passage_execution,
        "body_envelope": asdict(envelope),
        "environment_margin_m": edge_margin,
        "stair_edge_margin_m": stair_margin,
        "support_boundary_margin_checked": True,
        "environment_survey_height_m": survey_height,
        "spacing_m": spacing, "max_step_m": step, "max_grade": grade,
        "walkable_prim_patterns": patterns, "semantic_scene_files": semantic_files,
        "semantic_assets": assets, "node_count": len(points), "edge_count": len(edges),
        "height_changing_edges": int(np.count_nonzero(points[edges[:, 0], 2] != points[edges[:, 1], 2])),
        "component_count": component_count, "largest_component_nodes": int(np.bincount(labels).max()),
        "input_sha256": inputs, "output_sha256": {"support_graph.npz": file_hash(output / "support_graph.npz")},
    })
    write(output / "metadata.json", metadata)
    return metadata


def segment_cell(index, start, end, width, pad, band=ROOT_BAND_M):
    unit = end[:2] - start[:2]
    distance = np.linalg.norm(unit)
    unit /= distance
    basis = np.eye(3)
    basis[:2, :2] = [unit, [-unit[1], unit[0]]]
    longitudinal, lateral = basis[:2, :2] @ start[:2]
    grade = (end[2] - start[2]) / distance
    negative, positive = width
    cell = prism(f"XYZ{index:03d}", "Supported 3-D route segment",
                 (longitudinal - pad, longitudinal + distance + pad, lateral - negative, lateral + positive),
                 (grade, 0.), start[2] - longitudinal * grade, band)
    cell["A"] = (np.asarray(cell["A"]) @ basis).tolist()
    cell["vertices"] = (np.asarray(cell["vertices"]) @ basis).tolist()
    cell["terrain_gradient_xy"] = (grade * unit).tolist()
    cell["reference_start_ground_xyz_m"] = start.tolist()
    cell["reference_end_ground_xyz_m"] = end.tolist()
    return cell


def fit_path(path, supports, objects, max_step, *, keep_corners=False, ascent=False, envelope=BodyEnvelope()):
    # Shorten steering routes only where the shortcut has continuous support.
    # Refit a selected straight route with local volumes so an entrance jamb
    # does not restrict the body's entire flight of stairs.
    waypoints, cells = [path[0]], []
    extent = envelope.inflated_half_extent
    object_low = np.array([obj["low"] for obj in objects])
    object_high = np.array([obj["high"] for obj in objects])

    def checked_cell(index, start, end, width, band=envelope.root_band_m, pad=.16):
        cell = segment_cell(index, start, end, width, pad, band)
        corners = np.asarray(cell["vertices"])
        overlaps = ((object_low <= corners.max(0) + extent)
                    & (object_high >= corners.min(0) - extent)).all(axis=1)
        colliders = [objects[k] for k in np.flatnonzero(overlaps)]
        return cell if certify([cell], colliders, extent)["passed"] else None

    def fitted_cell(index, start, end, pad=.16):
        # A long extension past an otherwise clear bend can hit the wall.
        # Refit the full width at the shorter extension, then re-certify the
        # resulting volume and its measured overlap with adjacent cells.
        widths = (.26, .20, .14, .10, .06)
        for width in widths:
            cell = checked_cell(index, start, end, (width, width), pad=pad)
            if cell:
                break
        else:
            if keep_corners and pad > .065:
                return fitted_cell(index, start, end, pad=.065)
            return None
        dimensions = (width, width)
        if keep_corners:
            for widened in widths:
                if widened <= width:
                    break
                for candidate in ((widened, width), (width, widened)):
                    improved = checked_cell(index, start, end, candidate, pad=pad)
                    if improved:
                        cell, dimensions = improved, candidate
                        break
                if improved:
                    break
        if ascent and envelope.root_band_m == ROOT_BAND_M and end[2] > start[2] + .02:
            for bottom in (.20, .21, .22, .23):
                improved = checked_cell(index, start, end, dimensions, (bottom, ROOT_BAND_M[1]), pad=pad)
                if improved:
                    cell = improved
                    break
        return cell

    i = 0
    while i < len(path) - 1:
        start = path[i]
        ends = [i + 1] if keep_corners else range(len(path) - 1, i, -1)
        for j in ends:
            end = path[j]
            distance = np.linalg.norm(end[:2] - start[:2])
            if distance < 1e-6 or distance > 12. or not supports.supports_segment(start, end, max_step):
                continue
            # These are subdivisions of the verified terrain reference, not new
            # target footholds. The follower retains the original ground endpoints.
            count = max(1, math.ceil(distance / 2.)) if keep_corners else 1
            section = np.linspace(start, end, count + 1)
            fitted = []
            for first, last in zip(section, section[1:]):
                cell = fitted_cell(len(cells) + len(fitted), first, last)
                if cell is None:
                    break
                fitted.append(cell)
            if len(fitted) != count:
                continue
            waypoints.append(end)
            cells.extend(fitted)
            i = j
            break
        else:
            raise ValueError("Unable to fit a clear corridor around the supported path")
    return np.array(waypoints), cells


_ZH_CATEGORY = {
    "armchair":"扶手椅", "bench":"长椅", "book":"书", "bookcase":"书柜", "brochure stand":"宣传架",
    "coffee maker":"咖啡机", "coffee table":"茶几", "conference chair":"会议椅", "conference phone":"会议电话",
    "conference table":"会议桌", "console table":"玄关桌", "credenza":"边柜", "decorative bowl":"装饰碗",
    "decorative tray":"装饰托盘", "decorative vase":"装饰花瓶", "desk lamp":"台灯", "display shelf":"展示架",
    "document tray":"文件盘", "filing cabinet":"文件柜", "floor lamp":"落地灯", "floor plant":"落地绿植",
    "laptop":"笔记本电脑", "lectern":"讲台", "lounge sofa":"休闲沙发", "loveseat":"双人沙发",
    "magazine rack":"杂志架", "office desk":"办公桌", "ottoman":"脚凳", "paper cup":"纸杯",
    "paper towel dispenser":"纸巾盒", "paper tray":"纸盘", "pen holder":"笔筒", "picture frame":"相框",
    "potted succulent":"多肉盆栽", "presentation cart":"演示推车", "reception chair":"接待椅",
    "reception desk":"接待台", "side table":"边桌", "small plant":"小型绿植", "sofa":"沙发",
    "spare toilet paper pack":"备用卫生纸", "storage bookcase":"储物书柜", "table lamp":"台灯",
    "task chair":"办公椅", "throw pillow":"抱枕", "toilet suite":"坐便器", "trash bin":"垃圾桶",
    "trash can":"垃圾桶", "trophy":"奖杯", "vanity counter":"洗手台", "waiting bench":"等候长椅",
    "waiting sofa":"等候沙发", "wall clock":"挂钟", "wall mirror":"壁镜", "wall painting":"挂画",
    "wall shelf":"壁架", "waste bin":"垃圾桶", "water cooler":"饮水机", "water glass":"水杯",
    "whiteboard":"白板", "wireless presenter":"翻页笔", "bed":"床", "table":"桌子", "chair":"椅子",
    "tv":"电视", "cabinet":"柜子", "desk":"书桌", "nightstand":"床头柜", "dining table":"餐桌",
}


def instruction_for_goal(goal):
    target = goal["category"].replace("_", " ")
    relation = goal["relational_goal"]
    reference = relation["reference_category"].replace("_", " ")
    direction = relation["relation"]
    en = {"near": "next to", "above": "above", "below": "below", "in": "inside",
          "on": "on", "contain": "containing"}.get(direction, direction)
    zh = {"near": "旁边", "above": "上方", "below": "下方", "in": "里面",
          "on": "上面", "contain": "外侧"}.get(direction, "")
    ref_zh = _ZH_CATEGORY.get(reference.lower(), reference)
    obj_zh = _ZH_CATEGORY.get(target.lower(), target)
    description = f"{ref_zh}{zh}的{obj_zh}" if zh else obj_zh
    if direction == "contain":
        description = f"装有{ref_zh}的{obj_zh}"
    return {"en": f"Go to the {target} {en} the {reference}.",
            "zh": f"找到{description}。"}


def ascent_recovery_waypoints(control_path, first_flight):
    if type(first_flight) is not int or not 1 <= first_flight <= 100:
        raise ValueError("Ascent recovery start flight must be an integer in [1, 100]")
    rises = np.diff(control_path[:, 2])
    flights = np.flatnonzero(rises > .35) + 1
    if len(flights) < first_flight:
        return []
    return [int(index) for index in np.flatnonzero(rises > .02) + 1
            if index >= flights[first_flight - 1]]


def ascent_speed_zones(control_path, turn_slowdown_m):
    if not math.isfinite(turn_slowdown_m) or not .5 <= turn_slowdown_m <= 4.:
        raise ValueError("Ascent turn slowdown distance must be in [0.5, 4] metres")
    segments = np.diff(control_path, axis=0)
    flight_ends = np.flatnonzero(segments[:, 2] > .35) + 1
    headings = segments[:, :2] / np.linalg.norm(segments[:, :2], axis=1, keepdims=True)
    corners = np.flatnonzero(np.einsum("ij,ij->i", headings[:-1], headings[1:]) < .7) + 1
    slow = []
    for corner in corners:
        point = control_path[corner]
        slow.append({"min": (point + [-turn_slowdown_m, -turn_slowdown_m, -.4]).tolist(),
                     "max": (point + [turn_slowdown_m, turn_slowdown_m, .7]).tolist(), "speed": .4})
    for flight_end in flight_ends[1:]:
        a = control_path[flight_end - 1]
        b = control_path[min(flight_end + 1, len(control_path) - 1)]
        low, high = np.minimum(a, b), np.maximum(a, b)
        slow.append({"min": (low + [-.4, -.4, .1]).tolist(),
                     "max": (high + [.4, .4, .65]).tolist(), "speed": .4})
    return slow


def endpoint_node(positions, edges, xyz, supports, obstacles, spacing, max_step, name,
                  *, support_boundary=None, edge_margin=0.):
    """Attach an exact requested pose through supported, collision-checked local edges."""
    xyz = np.asarray(xyz, dtype=float)
    if support_boundary is not None and not support_boundary.clear_segments(
            xyz[None], xyz[None], edge_margin)[0]:
        raise ValueError(f"{name} {xyz.tolist()} lacks the environment edge margin")
    nearby = cKDTree(positions).query_ball_point(xyz, 1.5 * spacing)
    exact = next((i for i in nearby if np.linalg.norm(positions[i] - xyz) < 1e-8), None)
    if exact is not None:
        return positions, edges, exact

    if not obstacles.clearance(xyz[None], xyz[None], MIN_TURN_SPACE_M)[0]:
        raise ValueError(f"{name} {xyz.tolist()} is obstructed")
    candidates = [i for i in nearby if supports.supports_segment(xyz, positions[i], max_step)]
    if candidates:
        starts = np.repeat(xyz[None], len(candidates), axis=0)
        clear = obstacles.clearance(starts, positions[candidates], MIN_TURN_SPACE_M)
        if support_boundary is not None:
            clear &= support_boundary.clear_segments(starts, positions[candidates], edge_margin)
        candidates = np.asarray(candidates)[clear]
    if not len(candidates):
        raise ValueError(f"{name} {xyz.tolist()} has no supported, collision-free link to the map")
    index = len(positions)
    links = np.column_stack((candidates, np.repeat(index, len(candidates))))
    return np.vstack((positions, xyz)), np.vstack((edges, links)), index


def task_type(start_elevation, goal_elevation):
    if goal_elevation > start_elevation:
        return "upstairs"
    if goal_elevation < start_elevation:
        return "downstairs"
    return "flat"


def supported_route(path, supports, obstacles, max_step, task, locomotion, instruction,
                    goal_yaw, *, edge_margin=DEFAULT_MARGIN_M, stair_margin=None,
                    support_boundary=None, turn_support=None, preserve_entry=False):
    """Simplify one supported path using scene geometry for every terrain type."""
    waypoints = [path[0]]
    if stair_margin is None:
        stair_margin = max(edge_margin, DEFAULT_STAIR_EDGE_MARGIN_M)
    on_stairs = task in ("upstairs", "downstairs")
    side_margin = stair_margin if on_stairs else 0.
    lateral_cost = (support_boundary.lateral_penalty(path[:-1], path[1:], stair_margin=side_margin)
                    if support_boundary is not None else None)
    segment_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    turning_points = []
    if turn_support is not None and len(path) > 2:
        headings = np.arctan2(np.diff(path[:, 1]), np.diff(path[:, 0]))
        turns = abs(np.arctan2(np.sin(np.diff(headings)), np.cos(np.diff(headings))))
        changes_z = abs(np.diff(path[:, 2]))
        room = turn_support.margins(path, path[:, 2], support_only=True)
        turning_points = (np.flatnonzero((turns > math.pi/3)
                          & (changes_z[:-1] < .015) & (changes_z[1:] < .015)
                          & (room[1:-1] > .20)) + 1).tolist()
    if preserve_entry:
        # On descent a straight chord may swallow the entire top landing.
        # Retain the last supported sample before the first drop. Both chords
        # still undergo the normal sweep, support, and edge clearance checks.
        below = np.flatnonzero(path[:, 2] < path[0, 2] - LEVEL_TOLERANCE_M)
        if len(below) and below[0] > 1:
            turning_points = sorted(set(turning_points) | {int(below[0] - 1)})
    turning_points.append(len(path)-1)
    i = 0
    while i < len(path) - 1:
        # Keep the furthest straight connection that has continuous terrain
        # support and enough room for the selected locomotion policy.
        next_turn = next(k for k in turning_points if k > i)
        for j in range(next_turn, i, -1):
            a, b = path[i], path[j]
            distance = np.linalg.norm(b[:2] - a[:2])
            if not 1e-6 < distance <= 12. or not supports.supports_segment(a, b, max_step):
                continue
            if (obstacles.clearance(a[None], b[None], edge_margin)[0] and
                    (support_boundary is None or support_boundary.clear_segments(a[None], b[None], edge_margin)[0])):
                if lateral_cost is not None and j > i+1:
                    direct_cost = support_boundary.lateral_penalty(a[None], b[None], stair_margin=side_margin)[0]
                    reference_cost = np.average(lateral_cost[i:j], weights=segment_lengths[i:j])
                    if direct_cost > reference_cost + .05:
                        continue
                waypoints.append(b)
                i = j
                break
        else:
            raise ValueError("No continuous supported connection for the route")
    waypoints = np.asarray(waypoints)
    delta = waypoints[1] - waypoints[0]
    route = {"instruction": instruction, "waypoints": waypoints.tolist(),
             "root_clearance_m": obstacles.envelope.root_height_m,
             "environment_margin_m": edge_margin,
             "start_yaw": math.atan2(delta[1], delta[0]), "turn_threshold_rad": .6}
    if on_stairs:
        route["stair_edge_margin_m"] = stair_margin
    if goal_yaw is not None:
        route["goal_yaw_rad"] = goal_yaw
    if task == "upstairs":
        recovery = locomotion.get("ascent_recovery")
        if recovery:
            route["progress_recovery"] = {**recovery,
                                          "waypoints": list(range(1, len(waypoints))),
                                          "recover_when_turning": True}
        if locomotion.get("ascent_policy_sampling"):
            route["policy_sampling"] = locomotion["ascent_policy_sampling"]
        route["speed_zones"] = ascent_speed_zones(waypoints, float(locomotion.get("ascent_turn_slowdown_m", 2.5)))
    if task == "downstairs" and locomotion.get("descent_recovery"):
        route["progress_recovery"] = {**locomotion["descent_recovery"],
                                      "waypoints": list(range(1, len(waypoints))),
                                      "recover_when_turning": True}
    validate_route(route)
    return route, waypoints


def sample_surface(base, nav, output, config_path, *, fixed_task=None, assets_file=None,
                   observation_config=None):
    from pxr import Usd
    from ..config import ObservationConfig

    settings = read(config_path) if config_path else {}
    if fixed_task is not None:
        if settings.get("fixed_tasks"):
            raise ValueError("Supply fixed endpoints in the sampling file or the command line")
        settings["fixed_tasks"] = [fixed_task]
    explicit_maximum = "max_path_m" in settings
    if not explicit_maximum and not settings.get("fixed_tasks"):
        settings["max_path_m"] = 60.
    config = SamplingConfig.model_validate(settings)
    mode = config.endpoint_mode or ("object" if config.target_ids or observation_config else "support")
    if config.fixed_tasks:
        mode = "fixed"
    if mode == "support" and observation_config:
        raise ValueError("Terminal object visibility requires object endpoint mode")
    planning_envelope = BodyEnvelope(**nav.get("body_envelope", {}))
    headroom = nav.get("minimum_headroom_m")
    edge_margin = nav.get("environment_margin_m", DEFAULT_MARGIN_M)
    stair_margin = nav.get("stair_edge_margin_m", max(edge_margin, DEFAULT_STAIR_EDGE_MARGIN_M))
    if nav.get("passage_execution") and ("under_table" in config.task_types
                                         or any(item.passage_prim_path for item in config.fixed_tasks)):
        if any(not item.passage_prim_path for item in config.fixed_tasks):
            raise ValueError("Collect ordinary and WTW execution tasks in separate batches")
        # Only execution parameters change. Do not replace the graph or planner shape.
        nav = {**nav, **nav["passage_execution"]}
    if "under_table" in config.task_types and (not nav["locomotion"].get("wtw_profile") or mode != "support"):
        raise ValueError("Automatic under_table requires a crouch map and support sampling")
    if mode == "support" and nav["locomotion"].get("wtw_profile") and "under_table" not in config.task_types:
        raise ValueError("Use the standing map for ordinary tasks and the crouch map for under_table")
    scene = Path(nav["scene_usd"])
    stage = Usd.Stage.Open(str(scene))
    if not stage:
        raise ValueError(f"Unable to open {scene}")
    with np.load(base / "support_graph.npz", allow_pickle=False) as data:
        positions, edges = data["points"], data["edges"]

    objects, _ = collision_geometry(scene)
    envelope = BodyEnvelope(**nav.get("body_envelope", {}))
    obstacles = Obstacles(objects, envelope)
    planning_obstacles = (Obstacles(objects, planning_envelope, minimum_headroom_m=headroom)
                          if headroom is not None else obstacles)
    supports = Supports(objects, nav["walkable_prim_patterns"], nav["max_grade"])
    layers = scene_layers(scene)
    levels = {item["floor_index"]: item["ground_elevation_m"] for item in nav["levels"]}
    spacing, max_step = nav["spacing_m"], nav["max_step_m"]
    support_boundary = SupportedFootprints.from_supports(supports, max_step)
    if not nav.get("support_boundary_margin_checked"):
        edges = edges[support_boundary.clear_segments(positions[edges[:, 0]], positions[edges[:, 1]], edge_margin)]
    environment = EnvironmentBuilder(supports, objects, max_step_m=max_step,
                                     survey_height_m=nav.get("environment_survey_height_m", 4.))
    inputs = {str(base / "metadata.json"): file_hash(base / "metadata.json"),
              **{str(base / name): digest for name, digest in nav["output_sha256"].items()},
              **nav["input_sha256"]}
    for path in (config_path, assets_file, observation_config):
        if path:
            resolved = Path(path).resolve()
            inputs[str(resolved)] = file_hash(resolved)
    camera_settings = ObservationConfig.model_validate(read(observation_config)) if observation_config else None

    fixed_nodes = []
    for request in config.fixed_tasks:
        positions, edges, start = endpoint_node(positions, edges, request.start_position_m, supports,
                                                planning_obstacles, spacing, max_step, "Start",
                                                support_boundary=support_boundary, edge_margin=edge_margin)
        positions, edges, goal = endpoint_node(positions, edges, request.goal_position_m, supports,
                                               planning_obstacles, spacing, max_step, "Goal",
                                               support_boundary=support_boundary, edge_margin=edge_margin)
        fixed_nodes.append((start, goal, request))

    # A metric shortest reference is still calculated on the exact same edge
    # topology. For motion, softly prefer more support room where available.
    lateral_factors = 1. + 2. * support_boundary.lateral_penalty(
        positions[edges[:,0]], positions[edges[:,1]], stair_margin=stair_margin)
    graph, clearance = weighted_graph(positions, edges, spacing, edge_factors=lateral_factors)
    # Turns benefit from a contiguous, nearly level support patch. Walking
    # continues to use the step-connected footprint and its small edge margin.
    turn_support = SupportedFootprints(support_boundary.planes, support_boundary.polygons, max_step)
    turn_support.support_tolerance = LEVEL_TOLERANCE_M
    turn_room = turn_support.margins(positions, positions[:, 2], support_only=True)
    turn_factors = 1. + 8. * np.exp(-np.maximum(turn_room, 0.) / .18)
    linked = np.asarray(graph.getnnz(axis=1)) > 0
    floor_nodes = {floor: np.flatnonzero((abs(positions[:, 2] - z) <= .015) & linked)
                   for floor, z in levels.items()}
    floor_graphs = {floor: graph[ids][:, ids] for floor, ids in floor_nodes.items()}
    _, components = connected_components(graph)
    rng = np.random.RandomState(config.seed)
    shuffle = random.Random(config.seed)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    episodes, targets, outcomes = [], [], []
    rejected = Counter()
    geometry_only = []
    scene_graph, goals, hits = {}, [], []
    requested = len(config.fixed_tasks)
    action = config.collection_profile == "action"
    default_minimum = config.min_path_m if config.min_path_m is not None else (1. if action else 4.)

    def maximum_length(kind):
        if action and kind == "flat" and not explicit_maximum:
            return 4.
        return config.max_path_m

    execution_edges = {}

    def execution_path(points, topology, plan, limit, local_turn_factors):
        """Find a clearance-aware supported route for the selected locomotion.

        Standing locomotion also checks the available overhead space. Both
        costs and filtering use the original graph and preserve the endpoints.
        """
        from scipy.sparse import triu
        indices = np.asarray(plan["nodes"], dtype=int)
        first, last = indices[0], indices[-1]
        ends = points[[first, last]]
        if not obstacles.clearance(ends, ends, MIN_TURN_SPACE_M).all():
            raise ValueError("Endpoint lacks clearance for this controller")
        key = id(topology)
        if key not in execution_edges:
            # Check each undirected edge at most once for the remainder of this batch.
            pairs = triu(topology, k=1, format="coo")
            ok = obstacles.clearance(points[pairs.row], points[pairs.col], MIN_TURN_SPACE_M)
            pairs.data[~ok] = 0.
            pairs.eliminate_zeros()
            execution_edges[key] = (pairs + pairs.T).tocsr()
        safe = execution_edges[key]
        metric = safe.copy()
        starts = np.repeat(np.arange(len(points)), np.diff(safe.indptr))
        lengths = np.linalg.norm(points[starts] - points[safe.indices], axis=1)
        extra_cost = safe.data - lengths
        result = None
        fallback = None
        # Reduce the soft preference progressively when the requested metric
        # distance bound is tight, before falling back to a pure metric route.
        for weight in (1., .5, .25, .125, .0625):
            metric.data = lengths + weight * extra_cost
            planner_config = config.planner.model_copy(
                update={"turn_cost_m": config.planner.turn_cost_m * weight})
            weighted = plan_on_support(points, metric, first, last, planner_config, math.inf,
                                       turn_factors=local_turn_factors)
            if weighted["status"] == "success" and weighted["distance_m"] <= limit + 1e-8:
                result = {**weighted, "clearance_weight": weight}
                break
            if weighted["status"] == "success" or fallback is not None:
                continue
            costs, predecessors = dijkstra(metric, indices=first, return_predecessors=True)
            if not np.isfinite(costs[last]):
                break
            selected = [int(last)]
            while selected[-1] != first:
                selected.append(int(predecessors[selected[-1]]))
            selected.reverse()
            distance = float(np.linalg.norm(np.diff(points[selected], axis=0), axis=1).sum())
            if distance <= limit + 1e-8:
                fallback = {"status": "success", "nodes": selected, "distance_m": distance,
                            "cost_m": float(costs[last]), "clearance_weight": weight}
        if result is None:
            result = fallback or plan_shortest_on_support(points, safe, first, last, config.planner, limit)
        if result["status"] != "success":
            raise ValueError("No supported route for this controller: " + result["status"])
        return plan if result["nodes"] == plan["nodes"] else result

    def nearest_floor(node):
        return min(levels, key=lambda floor: abs(levels[floor] - positions[node, 2]))

    def make_episode(start, goal, start_floor, goal_floor, instruction, view=None, target=None, fixed=None,
                     passage_path=None):
        if components[start] != components[goal]:
            raise ValueError("Start and goal are in disconnected supported regions")
        task = task_type(levels[start_floor], levels[goal_floor])
        passage_path = passage_path or (fixed.passage_prim_path if fixed else None)
        kind = "under_table" if passage_path else task
        # Settling and stopping require a level four-foot patch. Apply this only
        # to automatic short actions. Fixed endpoints and support graphs stay intact.
        if action and not fixed and min(turn_room[start], turn_room[goal]) < .30 - 1.e-8:
            raise ValueError("action_endpoint_lacks_level_support")
        if kind not in config.task_types and not (fixed and passage_path and "flat" in config.task_types):
            raise ValueError(f"{task} is outside the requested task types")
        nodes = floor_nodes[start_floor]
        if task == "flat" and start in nodes and goal in nodes:
            search_positions, search_graph = positions[nodes], floor_graphs[start_floor]
            search_turn_factors = turn_factors[nodes]
            left, right = np.searchsorted(nodes, [start, goal])
        else:
            search_positions, search_graph, left, right = positions, graph, start, goal
            search_turn_factors = turn_factors
        limit = maximum_length(kind) if not fixed or explicit_maximum else math.inf
        plan = plan_shortest_on_support(search_positions, search_graph, left, right, config.planner, limit)
        if plan["status"] != "success":
            raise ValueError(plan["status"])
        path = search_positions[plan["nodes"]].copy()
        if fixed:
            path[0], path[-1] = fixed.start_position_m, fixed.goal_position_m

        minimum = (config.min_path_m or 0.) if fixed or passage_path else default_minimum
        if plan["distance_m"] + 1e-8 < minimum:
            raise ValueError("reference_path_too_short")
        stair_action = action and mode == "support" and kind in ("upstairs", "downstairs")
        if stair_action:
            stair_context(path)
        # Keep the graph's shortest reference even when a locomotion profile
        # requires a route with a higher overhead opening.
        indices = np.asarray(plan["nodes"], int)
        global_ids = nodes[indices] if search_graph is not graph else indices
        if headroom is not None and not fixed:
            geometry_only.append({"task": kind, "start_floor": start_floor, "goal_floor": goal_floor,
                                  "support_node_ids": global_ids.tolist(), "minimum_headroom_m": headroom,
                                  "reference_path_xyz_m": path.tolist(), "reference_length_m": plan["distance_m"],
                                  "execution_certified": False})
        passage = None
        if passage_path:
            # A shortest path that goes around the table is not a crossing.
            certify_overhead_passage(passage_path, path, objects, envelope)
        goal_yaw = fixed.goal_yaw_rad if fixed else (view["yaw_rad"] if view else None)
        execution = plan
        if not nav["locomotion"].get("wtw_profile"):
            execution = execution_path(search_positions, search_graph, plan, limit, search_turn_factors)
        seed_path = path if execution is plan else search_positions[execution["nodes"]]
        if stair_action:
            approach = stair_context(seed_path)
        if instruction is None:
            # The motion controller requires non-empty text. Keep the derived
            # navigation goal separate from any caller-provided instruction.
            x, y, z = path[-1]
            instruction = f"前往世界坐标（{x:g}, {y:g}, {z:g}）米处的目标点。"
        route, waypoints = supported_route(seed_path, supports, obstacles, max_step, task,
                                           nav["locomotion"], instruction, goal_yaw,
                                           edge_margin=edge_margin, stair_margin=stair_margin,
                                           support_boundary=support_boundary,
                                           turn_support=turn_support,
                                           preserve_entry=stair_action and task == "downstairs")
        length = float(np.linalg.norm(np.diff(waypoints, axis=0), axis=1).sum())
        if stair_action:
            check_landing_exit(waypoints)
        if not minimum - 1e-8 <= length <= limit + 1e-8:
            raise ValueError("path_length_outside_range")
        if not np.allclose(np.asarray(route["waypoints"])[[0, -1]], path[[0, -1]], rtol=0., atol=1e-8):
            raise ValueError("Route simplification changed a selected endpoint")

        if passage_path:
            from ..locomotion.posture import STANDING_ROOT_M, passage_schedule
            if not nav["locomotion"].get("wtw_profile"):
                raise ValueError("An overhead passage requires the configured crouch policy")
            passage = certify_overhead_passage(passage_path, waypoints, objects, envelope)
            route["overhead_passage"] = passage
            if fixed is None:
                route.update(root_clearance_m=STANDING_ROOT_M,
                             posture_schedule=passage_schedule(route["waypoints"], passage))
            validate_route(route)
        # The same complete supported free-space geometry is used for labels
        # and for the controller's small exterior edge margin.
        env_spec = environment.build(
            waypoints, scene_composition_sha256=composition_digest(layers),
            route_waypoints_sha256=route_digest(route["waypoints"]), scene_layers_sha256=layers)
        episode_id = f"{kind}_{len(episodes):04d}"
        source = {"mode": PLANNER, "endpoint_mode": mode, "algorithm": "A*", "objective": "xyz_length_m",
                  "reference_path_xyz_m": path.tolist(), "reference_length_m": float(plan["distance_m"]),
                  "corridor_ground_length_m": length, "expansions": plan["expansions"],
                  "support_graph_cost_m": float(plan["cost_m"]), "corridor_ground_path_xyz_m": waypoints.tolist(),
                  "ground_height_delta_m": float(path[-1, 2] - path[0, 2])}
        source.update(execution_rerouted=execution is not plan,
                      execution_reference_path_xyz_m=seed_path.tolist(),
                      execution_reference_length_m=float(execution["distance_m"]),
                      clearance_preference_weight=execution.get("clearance_weight", 0.))
        if not fixed:
            if headroom is not None:
                source["minimum_headroom_m"] = headroom
                geometry_only[-1].update(execution_certified=True, episode_id=episode_id,
                                         execution_rerouted=execution is not plan)
            source["support_node_ids"] = global_ids.tolist()
            source["support_graph_sha256"] = nav["output_sha256"]["support_graph.npz"]
        if fixed:
            if passage:
                source["overhead_passage"] = passage
            source["specified_endpoints"] = fixed.model_dump(mode="json", exclude_none=True)
            if fixed.instruction is not None:
                source["provided_instruction"] = fixed.instruction
        elif mode == "support":
            source.update(start_selection="opposite_table_sides" if passage else "sampled_support_nodes",
                          sampling_seed=config.seed)
            if stair_action:
                source.update(start_selection="stair_landings", **approach)
            if passage:
                source["overhead_passage"] = passage
        else:
            source.update(goal=target, instruction=instruction_for_goal(target), goal_viewpoint=view,
                          start_selection="room_2000_samples_5_medoids", static_goal_line_of_sight=True)
            if camera_settings is not None:
                source["goal_min_visible_pixels"] = camera_settings.goal_min_visible_pixels
                route["goal_visibility"] = {"prim_path": target["prim_path"],
                                            "min_pixels": camera_settings.goal_min_visible_pixels}
        recovery = route.get("progress_recovery", {})
        recovery_budget = recovery.get("max_attempts", 0) * (
            recovery.get("after_s", 0.) + recovery.get("duration_s", 0.))
        return {
            "id": episode_id, "episode_id": episode_id, "route_id": episode_id, "task": kind,
            **({"collection_profile": config.collection_profile} if config.collection_profile else {}),
            "scene_id": nav["scene_id"], "scene_usd": str(scene), "route": route,
            "environment_corridor": env_spec,
            "planned_cell_path": [cell["id"] for cell in env_spec["cells"]],
            "start_floor": start_floor, "goal_floor": goal_floor,
            "start_position_m": path[0].tolist(), "goal_position_m": path[-1].tolist(),
            "forward_speed_m_s": nav["locomotion"].get("forward_speed_m_s",
                {"downstairs": .3, "flat": .4, "upstairs": .5}[task]),
            "max_seconds": max(45., 20. + length * 5. + recovery_budget), "expert_seed_route": False,
            "robot_traversal_verified": False, "navigation_source": source,
        }

    if fixed_nodes:
        for start, goal, fixed in fixed_nodes:
            episodes.append(make_episode(start, goal, nearest_floor(start), nearest_floor(goal),
                                         fixed.instruction, fixed=fixed))
    elif mode == "support":
        profiles = ProfileEndpoints(levels, floor_nodes, positions, graph, turn_room, rng)

        def candidates(kind, limit):
            if action and kind in ("upstairs", "downstairs"):
                yield from profiles.stairs(kind, limit)
            elif config.collection_profile and kind != "under_table":
                yield from profiles.connected(kind, limit, default_minimum, maximum_length(kind))
            elif kind != "under_table":
                yield from endpoint_pairs(kind, levels, floor_nodes, positions, graph, clearance, rng,
                                          limit=limit, max_path_m=config.max_path_m)
            else:
                for pair in passage_candidates(positions, floor_nodes, objects, envelope, rng,
                                               min_path_m=config.min_path_m, max_path_m=config.max_path_m,
                                               planning_obstacles=planning_obstacles, random_endpoints=action):
                    yield dict(start=pair["start"], goal=pair["goal"], start_floor=pair["floor"],
                               goal_floor=pair["floor"], passage_path=pair["prim_path"])

        def automatic_episode(kind, pair):
            instruction = {"flat": "在平地行走。", "upstairs": "上楼。", "downstairs": "下楼。",
                           "under_table": "从桌子下面穿过去。"}[kind]
            return make_episode(instruction=instruction, **pair)

        selection = config
        if config.collection_profile == "journey":
            # A one-episode request must not always select the first task type.
            kinds = list(config.task_types)
            shuffle.shuffle(kinds)
            selection = config.model_copy(update={"task_types": kinds})
        requested, outcomes, rejected = collect_pairs(selection, episodes, candidates, automatic_episode)
    else:
        scenes = {data["floor_index"]: data for data in map(read, nav.get("semantic_scene_files", []))}
        if not scenes:
            raise ValueError("Provide the original floor scene JSON files for room sampling, or set fixed endpoints")
        assets = assets_file or nav.get("semantic_assets")
        catalog = ({rec["asset_id"]: SimpleNamespace(category=rec["category"])
                    for rec in read(assets)["assets"]} if assets else None)
        starts, rooms, scene_graph, goals, hits = support_scene_candidates(
            stage, floor_nodes, scenes, catalog, positions, config)
        requested = len(goals) * config.episodes_per_target
        if config.max_episodes is not None:
            requested = min(requested, config.max_episodes)
        sight = SightLines(objects)
        print(f"[Sampling] {sum(map(len, starts.values()))} room starts and {len(goals)} relational goals", flush=True)

        def visible(target, position, yaw, center):
            eye = position + [.1 * math.cos(yaw), .1 * math.sin(yaw), GO2_STANDING_CAMERA_HEIGHT_M]
            return sight.reaches(eye, center, target["prim_path"])

        for floor, target in goals:
            if len(episodes) >= requested:
                break
            goal_id = target["goal_id"]
            candidates = [(origin, start) for origin in starts for start in starts[origin]
                          if task_type(levels[origin], levels[floor]) in config.task_types]
            if not candidates:
                rejected["no_requested_start_floor"] += 1
                continue
            view = goal_viewpoint(target, rooms[floor][target["room_id"]], positions, floor_nodes[floor],
                                  clearance, spacing, config, rng, visible)
            if view is None:
                rejected["no_goal_viewpoint"] += 1
                outcomes.append({"goal_id": goal_id, "reason": "no_goal_viewpoint", "episodes": 0})
                continue
            targets.append({**target, "goal_viewpoints": [view]})
            shuffle.shuffle(candidates)
            accepted, attempts, failures = 0, 0, Counter()
            for origin, start in candidates[:51]:
                if accepted >= config.episodes_per_target or len(episodes) >= requested:
                    break
                attempts += 1
                try:
                    episode = make_episode(start, view["node"], origin, floor,
                                           instruction_for_goal(target)["en"], view=view, target=target)
                except ValueError as error:
                    failures[str(error)] += 1
                    continue
                episodes.append(episode)
                accepted += 1
            outcomes.append({"goal_id": goal_id, "attempts": attempts, "episodes": accepted,
                             "planning_failures": dict(failures)})
            rejected.update(failures)
            print(f"[Sampling] {goal_id}: {accepted} routes from {attempts} candidate starts", flush=True)
        write(output / "scene_graph.json", scene_graph)
        write(output / "goals.json", [goal for _, goal in goals])
        write(output / "targets.json", targets)

    write_lines(output / "episodes.jsonl", episodes)
    plan_metadata = {}
    if headroom is not None:
        write_lines(output / "planning_paths.jsonl", geometry_only)
        plan_metadata = {"minimum_headroom_m": headroom, "planning_path_count": len(geometry_only),
                         "support_graph_sha256": nav["output_sha256"]["support_graph.npz"],
                         "planning_paths_sha256": file_hash(output / "planning_paths.jsonl")}
    verify_files(inputs)
    report = seal({
        "schema_version": TASK_SCHEMA, "planner": PLANNER, "navigation_directory": str(base),
        "scene_id": nav["scene_id"], "locomotion": nav["locomotion"], "levels": nav["levels"],
        "sampling_corridor": "environment_corridor",
        "training_corridor": "navigation_corridor", "training_corridor_stage": "dataset_export",
        "environment_margin_m": edge_margin,
        "stair_edge_margin_m": stair_margin,
        "config": config.model_dump(mode="json"), "requested_episodes": requested,
        "endpoint_mode": mode, "search_objective": "xyz_length_m", **plan_metadata,
        "accepted_episodes": len(episodes), "rejected_candidates": dict(rejected),
        "target_results": outcomes, "rejected_targets": hits,
        "goal_observation_config": camera_settings.model_dump(mode="json") if camera_settings else None,
        "robot_traversal_verified": False, "input_sha256": inputs,
        "episodes_sha256": file_hash(output / "episodes.jsonl"),
    })
    write(output / "sampling_report.json", report)
    if not episodes:
        raise ValueError("No supported routes were certified; see sampling_report.json for rejection details")
    return report
