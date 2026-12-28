"""CPU-only generation from ground routes and linked labels for archived rollouts."""

from collections import Counter
import math
from pathlib import Path

from .dataset import SCHEMA as DATASET_SCHEMA, write_environment_labels
from .environment import EnvironmentBuilder, composition_digest, route_digest
from .io import file_hash, local_file, read, read_lines, safe_id, seal, verify_identity, write, write_lines
from .pipeline import configured_path
from .surface_graph import Supports
from .training_labels import write_training
from ..locomotion.build_corridor import collision_geometry
from ..locomotion.corridor import scene_layers


def load_environment(config_path):
    """No body, policy, controller or robot-filtered navigation map is loaded."""
    from pxr import Usd, UsdGeom

    config_path = Path(config_path).resolve()
    config = read(config_path)
    scene = configured_path(config_path, config["scene_usd"])
    stage = Usd.Stage.Open(str(scene))
    if (
        not stage
        or UsdGeom.GetStageUpAxis(stage) != "Z"
        or not math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0)
    ):
        raise ValueError("Expected a Z-up scene expressed in metres")
    settings = config.get("planning", {})
    layers = scene_layers(scene)
    objects, _ = collision_geometry(scene)
    supports = Supports(objects, config["walkable_prim_patterns"], float(settings.get("max_grade", 0.32)))
    builder = EnvironmentBuilder(
        supports,
        objects,
        max_step_m=float(settings.get("max_step_m", 0.06)),
        survey_height_m=float(settings.get("environment_survey_height_m", 4.0)),
    )
    if layers != scene_layers(scene):
        raise ValueError("Scene changed during geometry extraction")
    return builder, composition_digest(layers)


def from_ground_path(builder, digest, path, output):
    spec = builder.build(path, scene_composition_sha256=digest, route_waypoints_sha256=route_digest(path))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write(output / "ground_path_xyz_m.json", path)
    write(output / "environment_corridor.json", spec)
    return spec


def _verified(base, meta, name):
    path = local_file(base, name)
    if file_hash(path) != meta["files_sha256"].get(name):
        raise ValueError(f"Source data changed: {path}")
    return path


def _episode(builder, digest, base, meta, row, output):
    key = safe_id(row["episode_id"])
    paths = {
        field: _verified(base, meta, row[field]) for field in ("trajectory", "corridor", "states", "frames")
    }
    if any(path.parent != base / "episodes" / key for path in paths.values()):
        raise ValueError(f"Source index points outside episode {key}")
    trajectory, execution = read(paths["trajectory"]), read(paths["corridor"])
    states, frames = read_lines(paths["states"]), read_lines(paths["frames"])
    route = trajectory["nominal_ground_route"]["waypoints"]
    if (
        trajectory["episode_id"] != key
        or trajectory["recording_kind"] != "physics_rollout"
        or not trajectory["robot_traversal_verified"]
        or not row["robot_traversal_verified"]
        or trajectory["task"] != row["task"]
        or not states
        or not frames
        or len(states) != row["state_count"]
        or len(frames) != row["frame_count"]
        or digest != execution["scene_composition_sha256"]
        or route_digest(route) != execution["route_waypoints_sha256"]
    ):
        raise ValueError(f"Invalid recording or mismatched scene/route for {key}")
    for i, (state, xyz, t) in enumerate(
        zip(states, trajectory["reference_states"], trajectory["timestamps_s"], strict=True)
    ):
        if state["index"] != i or state["root_state"][:3] != xyz[:3] or state["time_s"] != t:
            raise ValueError(f"State no longer aligned with {key}")
    for frame in frames:
        i = frame["state_index"]
        if (
            not 0 <= i < len(states)
            or frame["time_s"] != states[i]["time_s"]
            or frame["body_state"][:3] != states[i]["root_state"][:3]
        ):
            raise ValueError(f"Frame no longer aligned with {key}")
    seed = (trajectory.get("navigation_source") or {}).get("corridor_ground_path_xyz_m", route)
    spec = builder.build(seed, scene_composition_sha256=digest, route_waypoints_sha256=route_digest(route))
    target = output / "episodes" / key
    target.mkdir(parents=True, exist_ok=False)
    kind = "under_table" if trajectory.get("overhead_passage") else row["task"]
    labels = write_environment_labels(target, spec, states, task=kind)
    source_episode = f"episodes/{key}/episode.json"
    if source_episode in meta["files_sha256"]:
        episode = read(_verified(base, meta, source_episode))
        labels.update(write_training(target, episode, states, trajectory["nominal_ground_route"],
                                     task=kind, objects=builder.objects))
    for field, value in labels.items():
        if isinstance(value, str):
            labels[field] = str((target / value).relative_to(output))
    return dict(
        episode_id=key,
        task=row["task"],
        kind="under_table" if trajectory.get("overhead_passage") else row["task"],
        source_dataset=str(base),
        source_identity=meta["identity"],
        **({"source_corridor": str(paths["corridor"])}
           if row["corridor"] == row.get("environment_corridor")
           else {"execution_corridor": str(paths["corridor"])}),
        source_frames=str(paths["frames"]),
        source_states=str(paths["states"]),
        state_count=len(states),
        frame_count=len(frames),
        cell_count=len(spec["cells"]),
        geometry_sha256=spec["geometry_sha256"],
        **labels,
    )


def label_datasets(builder, digest, datasets, output):
    """Consume checksummed index and motion files. Never copy or rewrite source RGB-D."""
    output = Path(output).resolve()
    sources = [Path(path).resolve() for path in datasets]
    if not sources or any(output.is_relative_to(source) for source in sources):
        raise ValueError("Provide one or more datasets and a separate new output directory")
    output.mkdir(parents=True, exist_ok=False)
    episodes = []
    for base in sources:
        meta = verify_identity(read(base / "metadata.json"), DATASET_SCHEMA)
        index = read_lines(_verified(base, meta, "episodes.jsonl"))
        if not index or len(index) != meta["episode_count"]:
            raise ValueError("Invalid source episode count")
        for row in index:
            episodes.append(_episode(builder, digest, base, meta, row, output))
    write_lines(output / "episodes.jsonl", episodes)
    totals = {
        name: sum(ep[name] for ep in episodes)
        for name in ("state_count", "frame_count", "cell_count", "environment_uncovered_state_count",
                     "navigation_uncovered_state_count")
    }
    summary = seal(
        dict(
            schema_version="legoscene.environment_labels.3d.v1",
            scope="Linked labels for archived rollouts. No new simulation or RGB-D copy.",
            scene_composition_sha256=digest,
            episode_count=len(episodes),
            counts_by_kind=dict(Counter(ep["kind"] for ep in episodes)),
            **totals,
            episodes=episodes,
            files_sha256={str(f.relative_to(output)): file_hash(f) for f in output.rglob("*") if f.is_file()},
        )
    )
    write(output / "summary.json", summary)
    return summary
