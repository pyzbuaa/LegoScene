"""VLNTube relationship/face algorithms; see vlntube.LICENSE.

Original functions are kept verbatim. Only point-cloud queries use SciPy
instead of sklearn; scene hierarchy and navigation grids are adapted locally.
"""

from dataclasses import dataclass
import random

import numpy as np
from scipy.spatial import ConvexHull, Delaunay, QhullError, cKDTree


def calculate_distance_between_two_point_clouds(a, b):
    return float(cKDTree(a).query(b)[0].min())


def is_inside(src_pts, target_pts, thresh=.5):
    try:
        hull = ConvexHull(target_pts)
        inside = Delaunay(target_pts[hull.vertices]).find_simplex(src_pts) >= 0
    except QhullError:
        return False
    return bool(inside.sum() > thresh * len(src_pts))



DISTANCE_CLOSE_THRESHOLD = 0.5


MAX_TOUCHING_DISTANCE = 0.06


MIN_ABOVE_BELOW_DISTANCE = 0.05


MAX_SUPPORTING_AREA_RATIO = 1.5


MIN_SUPPORTED_AREA_RATIO = 0.3


MIN_ABOVE_BELOW_AREA_RATIO = 0.2


INSIDE_PROPORTION_THRESHOLD = 0.5


Z_DIST_EXPANSION_FACTOR = 0.15


NEAR_IOU_THRESHOLD = 0.001


Z_CENTER_EPSILON = 0.01


@dataclass
class ObjectBounds:
    """Bounding information for a single object instance."""

    point_cloud: np.ndarray
    min_point: np.ndarray
    max_point: np.ndarray


def iou_2d_via_boundaries(
    min_a: np.ndarray,
    max_a: np.ndarray,
    min_b: np.ndarray,
    max_b: np.ndarray,
) -> tuple[float, list[float], list[float]]:
    """Compute 2D IoU and area ratios from axis-aligned bounding boxes.

    Args:
        min_a: Min corner of box A ``(x, y, ...)``.
        max_a: Max corner of box A.
        min_b: Min corner of box B.
        max_b: Max corner of box B.

    Returns:
        Tuple of ``(iou, [inter/area_a, inter/area_b], [area_a/area_b, area_b/area_a])``.
    """
    x_overlap = max(0, min(max_a[0], max_b[0]) - max(min_a[0], min_b[0]))
    y_overlap = max(0, min(max_a[1], max_b[1]) - max(min_a[1], min_b[1]))
    inter_area = x_overlap * y_overlap

    area_a = (max_a[0] - min_a[0]) * (max_a[1] - min_a[1])
    area_b = (max_b[0] - min_b[0]) * (max_b[1] - min_b[1])

    union = area_a + area_b - inter_area
    if union == 0 or area_a == 0 or area_b == 0:
        return 0.0, [0.0, 0.0], [0.0, 0.0]

    iou = inter_area / float(union)
    i_ratios = [inter_area / float(area_a), inter_area / float(area_b)]
    a_ratios = [area_a / area_b, area_b / area_a]

    return iou, i_ratios, a_ratios


def infer_spatial_relationship(
    a: ObjectBounds,
    b: ObjectBounds,
) -> tuple[str | None, str | None, float]:
    """Infer the spatial relationship between two objects.

    The decision follows a priority chain:
    1. Too far apart → ``(None, None, dist)``
    2. Above / below (vertical separation with 2D overlap)
    3. Near (no 2D overlap)
    4. In / contain (one inside the other)
    5. On / below (support relationship with vertical sanity check)
    6. Otherwise → ``(None, None, dist)``

    Args:
        a: Bounds of the first object.
        b: Bounds of the second object.

    Returns:
        ``(rel_a_to_b, rel_b_to_a, distance)`` where the relationship strings
        describe A's relation to B and B's relation to A respectively.
    """
    dist = calculate_distance_between_two_point_clouds(a.point_cloud, b.point_cloud)

    if dist > DISTANCE_CLOSE_THRESHOLD:
        return None, None, dist

    a_bottom_b_top_dist = b.min_point[2] - a.max_point[2]
    a_top_b_bottom_dist = a.min_point[2] - b.max_point[2]

    # --- Above / below ---
    if a_bottom_b_top_dist > 0 or a_top_b_bottom_dist > 0:
        z_dist = max(a_bottom_b_top_dist, a_top_b_bottom_dist)
        expansion = Z_DIST_EXPANSION_FACTOR * z_dist
        _, i_ratios, _ = iou_2d_via_boundaries(
            a.min_point - expansion, a.max_point + expansion,
            b.min_point - expansion, b.max_point + expansion,
        )
        i_target_ratio, i_anchor_ratio = i_ratios

        if (a_bottom_b_top_dist > MIN_ABOVE_BELOW_DISTANCE
                and max(i_anchor_ratio, i_target_ratio) > MIN_ABOVE_BELOW_AREA_RATIO):
            return "below", "above", dist
        if (a_top_b_bottom_dist > MIN_ABOVE_BELOW_DISTANCE
                and max(i_anchor_ratio, i_target_ratio) > MIN_ABOVE_BELOW_AREA_RATIO):
            return "above", "below", dist

    # --- 2D IoU analysis ---
    iou, i_ratios, a_ratios = iou_2d_via_boundaries(
        a.min_point, a.max_point, b.min_point, b.max_point,
    )
    i_target_ratio, i_anchor_ratio = i_ratios
    target_anchor_area_ratio, anchor_target_area_ratio = a_ratios

    # Near (no overlap)
    if iou < NEAR_IOU_THRESHOLD:
        return "near", "near", dist

    # --- In / contain ---
    if dist < MAX_TOUCHING_DISTANCE:
        if is_inside(src_pts=a.point_cloud, target_pts=b.point_cloud,
                     thresh=INSIDE_PROPORTION_THRESHOLD):
            return "in", "contain", dist
        if is_inside(src_pts=b.point_cloud, target_pts=a.point_cloud,
                     thresh=INSIDE_PROPORTION_THRESHOLD):
            return "contain", "in", dist

    # --- On / support ---
    a_supported_by_b = (
        dist < MAX_TOUCHING_DISTANCE
        and i_target_ratio > MIN_SUPPORTED_AREA_RATIO
        and abs(a_top_b_bottom_dist) <= MAX_TOUCHING_DISTANCE
        and target_anchor_area_ratio < MAX_SUPPORTING_AREA_RATIO
    )
    a_supporting_b = (
        dist < MAX_TOUCHING_DISTANCE
        and i_anchor_ratio > MIN_SUPPORTED_AREA_RATIO
        and abs(a_bottom_b_top_dist) <= MAX_TOUCHING_DISTANCE
        and anchor_target_area_ratio < MAX_SUPPORTING_AREA_RATIO
    )

    # Z-center sanity check: reject labels that contradict vertical ordering
    center_a_z = (a.min_point[2] + a.max_point[2]) / 2
    center_b_z = (b.min_point[2] + b.max_point[2]) / 2
    if a_supported_by_b and not (center_a_z - center_b_z > Z_CENTER_EPSILON):
        a_supported_by_b = False
    if a_supporting_b and not (center_b_z - center_a_z > Z_CENTER_EPSILON):
        a_supporting_b = False

    if a_supported_by_b:
        return "on", "below", dist
    if a_supporting_b:
        return "below", "on", dist

    return None, None, dist


def _is_relationship_unique(source_id: str, target_id: str, scene_data: dict) -> tuple:
    """
    A helper function to check for one-way uniqueness (relational and semantic).

    Args:
        source_id: The starting object's ID.
        target_id: The target object's ID.
        scene_data: The full scene graph.

    Returns:
        A tuple (is_unique, uniqueness_type, relationship_name).
        Returns (False, None, None) if not unique.
    """
    source_object = scene_data.get(source_id)
    if not source_object:
        return False, None, None

    nearby_objects = source_object.get("nearby_objects", {})
    target_details = nearby_objects.get(target_id)
    if not target_details:
        return False, None, None # No direct relationship found

    # This is the relationship from the source's perspective (e.g., target is "on" source)
    relation = target_details[0]

    # 1. Relational Check: Is this the ONLY object with this relationship?
    relation_count = sum(1 for r in nearby_objects.values() if r[0] == relation)
    if relation_count == 1:
        return True, "relationally unique", relation

    # 2. Semantic Check: Is this the ONLY object of its CATEGORY with this relationship?
    target_object = scene_data.get(target_id)
    if not target_object:
        return False, None, None
    # target_category = target_object.get("category")
    target_category = target_object.get("category").split('_')[0] # Use only the main category part

    semantic_count = 0
    for obj_id, details in nearby_objects.items():
        if details[0] == relation:
            obj_data = scene_data.get(obj_id)
            # if obj_data and obj_data.get("category")== target_category:
            if obj_data and obj_data.get("category").split('_')[0] == target_category:
                semantic_count += 1

    if semantic_count == 1:
        return True, "semantically unique", relation

    return False, None, None


def find_bidirectionally_unique_objects_debug(
    scene_data: dict,
    n: int,
    source_blacklist: list = None,
    target_blacklist: list = None,
    debug: bool = False
) -> tuple | list:
    """
    Finds bidirectionally unique relationships and returns them in two formats.

    In normal mode, returns a tuple: (list_of_strings, structured_dictionary).
    In debug mode, returns a single list of debug strings.

    Args:
        scene_data, n, source_blacklist, target_blacklist, debug...

    Returns:
        A tuple containing a list of descriptive strings and a structured
        dictionary, or a single list if in debug mode.
    """
    if source_blacklist is None: source_blacklist = []
    if target_blacklist is None: target_blacklist = []

    # --- INITIALIZE RETURN STRUCTURES ---
    descriptive_list = []
    structured_dict = {
        "sem": [],
        "rel": []
    }
    rel_mapping = {"semantically unique":"sem","relationally unique":"rel"}
    debug_findings = []

    all_object_ids = list(scene_data.keys())
    if source_blacklist:
        all_object_ids = [
            obj_id for obj_id in all_object_ids
            if not any(keyword in obj_id for keyword in source_blacklist)
        ]

    random.shuffle(all_object_ids)

    for source_id in all_object_ids:
        if not debug and len(descriptive_list) >= n: break

        source_object = scene_data.get(source_id)
        if not source_object: continue

        nearby_objects = source_object.get("nearby_objects", {})

        for target_id in nearby_objects.keys():
            if any(keyword in target_id for keyword in target_blacklist): continue

            # Forward Check (Source -> Target)
            is_forward_unique, f_type, f_relation = _is_relationship_unique(source_id, target_id, scene_data)

            if is_forward_unique:
                # Reverse Check (Target -> Source)
                is_reverse_unique, r_type, r_relation = _is_relationship_unique(target_id, source_id, scene_data)

                if debug:
                    if not is_reverse_unique:
                        desc = f"one-way unique (reverse check failed): '{target_id}' and '{source_id}' have relationship '{f_relation}' ({f_type.split()[0]} unique), but the reverse check is not unique."
                        if desc not in debug_findings: debug_findings.append(desc)
                elif is_reverse_unique:
                    # --- BUILD DESCRIPTIVE STRING ---
                    desc = f"bidirectionally unique: ('{target_id}' [{f_relation}, {f_type.split()[0]}]) <=> ('{source_id}' [{r_relation}, {r_type.split()[0]}])"
                    reverse_desc = f"bidirectionally unique: ('{source_id}' [{r_relation}, {r_type.split()[0]}]) <=> ('{target_id}' [{f_relation}, {f_type.split()[0]}])"

                    if desc not in descriptive_list and reverse_desc not in descriptive_list:
                        descriptive_list.append(desc)

                        # --- BUILD STRUCTURED DICTIONARY ITEM ---
                        structured_item = {
                            "object_1_id": target_id,
                            "object_1_relation_to_2": f_relation,
                            "object_2_id": source_id,
                            "object_2_relation_to_1": r_relation
                        }
                        # Add to the correct list based on the forward check type
                        structured_dict[ rel_mapping[f_type]].append(structured_item)

                        if len(descriptive_list) >= n:
                            return descriptive_list, structured_dict

    if debug:
        return debug_findings
    else:
        return descriptive_list, structured_dict


def get_opposing_faces_info(min_points, max_points):
    """
    Analyze a bounding box, find the two largest opposing side faces,
    and return their respective center points and normals.
    Ignores top and bottom faces.
    """
    min_p, max_p = np.array(min_points), np.array(max_points)

    dimensions = max_p - min_p

    side_areas = {
        "YZ": dimensions[1] * dimensions[2],
        "XZ": dimensions[0] * dimensions[2]
    }

    if not side_areas or max(side_areas.values()) < 1e-6:
        # If side face area is too small, provide a default fallback (unlikely to trigger)
        largest_face_axes = "YZ"
    else:
        largest_face_axes = max(side_areas, key=side_areas.get)

    box_center = (min_p + max_p) / 2

    if largest_face_axes == "XZ":
        # Face parallel to XZ plane, normal along Y-axis
        face1_center = np.array([box_center[0], min_p[1], box_center[2]])
        face1_normal = np.array([0, -1, 0])
        face2_center = np.array([box_center[0], max_p[1], box_center[2]])
        face2_normal = np.array([0, 1, 0])
    else: # YZ
        # Face parallel to YZ plane, normal along X-axis
        face1_center = np.array([min_p[0], box_center[1], box_center[2]])
        face1_normal = np.array([-1, 0, 0])
        face2_center = np.array([max_p[0], box_center[1], box_center[2]])
        face2_normal = np.array([1, 0, 0])

    return (
        {"center": face1_center, "normal": face1_normal},
        {"center": face2_center, "normal": face2_normal}
    )
