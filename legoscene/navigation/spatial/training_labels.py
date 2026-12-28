"""Derive portable training prisms from measured motion and optional table meshes.

Export consumes the original assets. Validation replays the geometry calculation
from sealed per-pose extents and first-hit surfaces, without Isaac Sim or USD.
"""

from pathlib import Path

import numpy as np

from .io import identity, read, read_lines, seal, verify_identity, write, write_lines

VERSION = 7
ARCHIVED_VERSIONS = (1, 2, 3, 4, 5, 6)
SUPPORTED_VERSIONS = (*ARCHIVED_VERSIONS, VERSION)
ENVELOPE_SCHEMA = "legoscene.go2_envelopes.3d.v1"
PATHS = {
    "training_corridor": "training_corridor.json",
    "training_annotations": "training_annotations.jsonl",
    "motion_envelopes": "motion_envelopes.json",
    "passage_corridor": "passage_corridor.json",
}


def metadata(items):
    fitted = [item for item in items if "training_height_version" in item]
    if not fitted:
        return {}
    version = fitted[0]["training_height_version"]
    if any(
        type(i["training_height_version"]) is not int or i["training_height_version"] != version
        for i in fitted
    ) or version not in SUPPORTED_VERSIONS:
        raise ValueError("Mixed or unsupported training height versions")
    return {
        "training_height_version": version,
        "training_episode_count": len(fitted),
        "motion_episode_count": sum("motion_envelopes" in item for item in fitted),
        "passage_episode_count": sum("passage_corridor" in item for item in fitted),
        "training_height_convention": (
            "Use training_corridor and training_annotations together, indexed by frame.state_index. "
            "height_m is the local vertical span in metres. Supervise heights only where height_mask is true. "
            "Measured passage heights describe the nearest overhead obstacle. Other targets bound the "
            "sampled motion within scene constraints. Width is measured at root height, without body erosion."
        ),
    }


def check_versions(meta, items):
    expected = metadata(items)
    # The earlier passage-only exporter predates FK and uses v1 navigation.
    if "passage_height_version" in meta:
        count = sum("passage_corridor" in x for x in items)
        if (
            expected
            or not count
            or meta.get("navigation_label_version") != 1
            or type(meta["passage_height_version"]) is not int
            or meta["passage_height_version"] != 1
        ):
            raise ValueError("Invalid archived passage height version")
        expected["passage_episode_count"] = count
    elif not expected and any("passage_corridor" in x for x in items):
        raise ValueError("Missing passage height version")
    for name in (
        "training_height_version",
        "training_episode_count",
        "motion_episode_count",
        "passage_episode_count",
    ):
        if (
            (name in meta) != (name in expected)
            or name in expected
            and (type(meta[name]) is not int or meta[name] != expected[name])
        ):
            raise ValueError("Invalid training height version or counts")
    if "training_height_version" in expected and meta.get("navigation_label_version") != 2:
        raise ValueError("Integrated training requires navigation labels v2")


def _owner(episode, route):
    key = (episode.get("route", {}).get("overhead_passage") or {}).get("prim_path")
    if not key or key != (route.get("overhead_passage") or {}).get("prim_path"):
        raise ValueError("Missing or inconsistent passage owner")
    return key


def _binding(nav, episode, records):
    return {
        "source_navigation_identity": nav["identity"],
        "robot_usd": episode["robot_usd"],
        "joint_names": episode["joint_names"],
        "states_sha256": identity(records),
    }


def _measure(nav, rows, episode, records):
    from ..locomotion.corridor import scene_layers
    from .adaptive_envelope import measure_envelopes

    robot = episode["robot_usd"]
    if not Path(robot).is_file():
        raise FileNotFoundError(f"Missing recorded Go2 USD for motion labels: {robot}")
    layers = scene_layers(robot)
    tangents = [r["tangent_xy"] if np.linalg.norm(r["tangent_xy"]) > 1e-8 else [1.0, 0.0] for r in rows]
    sizes = measure_envelopes(robot, episode["joint_names"], records, tangents)
    if layers != scene_layers(robot):
        raise ValueError("Go2 asset changed during motion measurement")
    return seal(
        {
            "schema_version": ENVELOPE_SCHEMA,
            **_binding(nav, episode, records),
            "robot_layers_sha256": layers,
            "envelopes": sizes,
        }
    )


def _compose(nav, rows, episode, records, route, passage, motion, environment, *, version=VERSION):
    from .training_sections import refresh_sections

    if motion is not None:
        verify_identity(motion, ENVELOPE_SCHEMA)
        if any(motion.get(k) != v for k, v in _binding(nav, episode, records).items()):
            raise ValueError("Motion envelope input does not match this recording")
    if passage is not None:
        from .passage_training import compose_training

        nav, rows = compose_training(nav, rows, passage, _owner(episode, route))
    if motion is not None:
        from .motion_height import (
            LEGACY_TOP_MARGIN_M,
            TOP_MARGIN_M,
            apply_motion_height,
        )

        if passage is None and any(s["kind"] == "stairs" for s in nav["segments"]):
            from .stair_sections import expand_stair_sections

            nav = expand_stair_sections(nav, rows, environment)

        phases = [r.get("motion_phase") or r.get("jump_phase") or r.get("posture_phase") for r in records]
        # A support discontinuity or a jump command is insufficient evidence for flight.
        nav, rows = apply_motion_height(
            nav,
            rows,
            motion["envelopes"],
            phases,
            aerial_verified=episode.get("aerial_free_space_validated") is True,
            top_margin_m=LEGACY_TOP_MARGIN_M if version == 1 else TOP_MARGIN_M,
        )
    rows = refresh_sections(nav, rows)
    if version >= 3:
        from .training_width import taper_width

        nav, rows = taper_width(nav, rows)
    if version >= 4 and motion is not None and passage is None:
        from .landing_turns import round_landings

        nav, rows = round_landings(nav, rows, environment)
    if version >= 7:
        from .training_continuity import continuous_outline

        nav, rows = continuous_outline(nav, rows, environment)
    elif version >= 5:
        from .training_outline import smooth_outline

        nav, rows = smooth_outline(nav, rows, environment, overlap=version >= 6)
    details = {
        "training_height_version": version,
        "training_uncovered_state_count": sum(not r["covered"] for r in rows),
        "training_height_count": sum(r["height_mask"] for r in rows),
    }
    if passage is not None:
        details["passage_height_count"] = sum(r["height_status"] == "measured_clearance" for r in rows)
    return nav, rows, details


def write_training(target, episode, records, route, *, task, objects=None):
    """Augment a v2 export. Legacy data without a robot binding keeps the geometry stream."""
    target = Path(target)
    table = task == "under_table"
    robot = bool(episode.get("robot_usd") and episode.get("joint_names"))
    if not (robot or table):
        return {}
    if any((target / name).exists() for name in PATHS.values()):
        raise FileExistsError("Training labels already exist")
    nav = read(target / "navigation_corridor.json")
    rows = read_lines(target / "navigation_annotations.jsonl")
    motion = _measure(nav, rows, episode, records) if robot else None
    passage = None
    if table:
        from .passage_training import label_passage

        owner = _owner(episode, route)
        if objects is None:
            from ..locomotion.build_corridor import collision_geometry
            from ..locomotion.corridor import scene_digest

            scene = episode["scene"]
            digest = read(target / "environment_corridor.json")["scene_composition_sha256"]
            if scene_digest(scene) != digest:
                raise ValueError("Passage scene differs from recorded environment")
            objects, _ = collision_geometry(scene)
            if scene_digest(scene) != digest:
                raise ValueError("Passage scene changed during geometry extraction")
        passage, _ = label_passage(nav, rows, objects, owner)
    details = _write_targets(target, nav, rows, episode, records, route, passage, motion)
    for field, value in (("motion_envelopes", motion), ("passage_corridor", passage)):
        if value is not None:
            write(target / PATHS[field], value)
            details[field] = PATHS[field]
    return details


def _write_targets(target, nav, rows, episode, records, route, passage, motion):
    fitted, states, details = _compose(
        nav, rows, episode, records, route, passage, motion, read(target / "environment_corridor.json")
    )
    write(target / PATHS["training_corridor"], fitted)
    details["training_corridor"] = PATHS["training_corridor"]
    write_lines(target / PATHS["training_annotations"], states)
    details["training_annotations"] = PATHS["training_annotations"]
    return details


def upgrade_training(folder, item, route):
    """Refit from validated portable evidence, without access to original USD files."""
    if item.get("training_height_version") not in ARCHIVED_VERSIONS or any(
        (folder / PATHS[key]).exists() for key in ("training_corridor", "training_annotations")
    ):
        raise ValueError("Expected an archived training episode without derived output files")
    return _write_targets(
        folder,
        read(folder / "navigation_corridor.json"),
        read_lines(folder / "navigation_annotations.jsonl"),
        read(folder / "episode.json"),
        read_lines(folder / "steps.jsonl"),
        route,
        read(folder / PATHS["passage_corridor"]) if "passage_corridor" in item else None,
        read(folder / PATHS["motion_envelopes"]) if "motion_envelopes" in item else None,
    )


def check_paths(folder, item, episode, trajectory, *, version):
    active = "training_height_version" in item
    if "passage_height_version" in trajectory:
        if (
            active
            or version != 1
            or item["task"] != "under_table"
            or type(trajectory["passage_height_version"]) is not int
            or trajectory["passage_height_version"] != 1
            or "motion_envelopes" in item
            or "training_height_count" in item
        ):
            raise ValueError("Invalid archived passage binding")
        return {k: v for k, v in PATHS.items() if k != "motion_envelopes"}
    robot = active and bool(episode.get("robot_usd") and episode.get("joint_names"))
    table = active and item["task"] == "under_table"
    key = "training_height_version"
    if (
        active != (key in trajectory)
        or active
        and (
            type(item[key]) is not int
            or type(trajectory[key]) is not int
            or item[key] not in SUPPORTED_VERSIONS
            or trajectory[key] != item[key]
            or version != 2
            or not (robot or table)
        )
    ):
        raise ValueError("Inconsistent training height binding")
    expected = {
        k: v
        for k, v in PATHS.items()
        if active
        and (
            k.startswith("training_")
            or (k == "motion_envelopes" and robot)
            or (k == "passage_corridor" and table)
        )
    }
    for k, name in PATHS.items():
        if k not in expected and ((folder / name).exists() or (not k.startswith("training_") and k in item)):
            raise ValueError("Unexpected integrated training files")
    for k, flag in (
        ("training_uncovered_state_count", active),
        ("training_height_count", active),
        ("passage_height_count", table),
    ):
        if (k in item) != flag:
            raise ValueError("Missing or unexpected training counts")
    return expected


def verify_training(folder, item, nav, rows, episode, records, route):
    motion = read(folder / PATHS["motion_envelopes"]) if "motion_envelopes" in item else None
    passage = read(folder / PATHS["passage_corridor"]) if "passage_corridor" in item else None
    if "training_height_version" in item:
        spec, states, counts = _compose(
            nav,
            rows,
            episode,
            records,
            route,
            passage,
            motion,
            read(folder / "environment_corridor.json"),
            version=item["training_height_version"],
        )
    else:
        from .passage_training import compose_training

        spec, states = compose_training(nav, rows, passage, _owner(episode, route))
        counts = {
            "passage_height_count": sum(r["height_mask"] for r in states),
            "training_uncovered_state_count": sum(not r["covered"] for r in states),
        }
    if (
        identity(read(folder / PATHS["training_corridor"])) != identity(spec)
        or identity(read_lines(folder / PATHS["training_annotations"])) != identity(states)
        or any(type(item.get(k)) is not int or item[k] != v for k, v in counts.items())
    ):
        raise ValueError("Inconsistent passage or motion training geometry, heights or masks")
