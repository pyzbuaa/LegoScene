"""Add measured navigation labels to an archived, portable 3-D dataset on CPU."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from . import dataset as portable
from . import training_labels
from .io import (
    file_hash,
    local_file,
    read,
    read_lines,
    seal,
    verify_identity,
    write,
    write_lines,
)


def _source_file(source, name):
    # A portable bundle never has to follow a symlink or use an absolute path.
    path = local_file(source, name)
    if str(path.relative_to(source)) != name or not path.is_file():
        raise ValueError(f"Non-canonical or missing source file: {name}")
    return path


def _add_labels(root, item, hashes):
    trajectory_path = root / item["trajectory"]
    if file_hash(trajectory_path) != hashes[item["trajectory"]]:
        raise ValueError("Source trajectory changed during copy")
    episode = trajectory_path.parent
    trajectory = read(trajectory_path)
    trajectory.pop("passage_height_version", None)
    route = trajectory["nominal_ground_route"]
    if item.get("training_height_version") in training_labels.ARCHIVED_VERSIONS:
        fields = training_labels.upgrade_training(episode, item, route)
    else:
        fields = portable.write_navigation_labels(
            episode,
            read(root / item["environment_corridor"]),
            read_lines(root / item["environment_annotations"]),
            task=item["task"],
        )
        fields.update(
            training_labels.write_training(
                episode,
                read(episode / "episode.json"),
                read_lines(root / item["states"]),
                route,
                task=item["task"],
            )
        )
    if "training_height_version" in fields:
        trajectory["training_height_version"] = fields["training_height_version"]
    for name, value in fields.items():
        item[name] = str((episode / value).relative_to(root)) if isinstance(value, str) else value
    trajectory["navigation_label_version"] = portable.NAVIGATION_LABEL_VERSION
    write(trajectory_path, trajectory)
    for name in ("trajectory", *(k for k, v in fields.items() if isinstance(v, str))):
        hashes[item[name]] = file_hash(root / item[name])


def backfill_dataset(dataset, output):
    """Publish a new self-contained copy, preserving the original RGB-D and motion files."""
    source, output = Path(dataset).resolve(), Path(output)
    if output.resolve().is_relative_to(source):
        raise ValueError("Choose a separate output directory outside the original dataset")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output = output.resolve()
    meta = verify_identity(read(_source_file(source, "metadata.json")), portable.SCHEMA)
    _source_file(source, "episodes.jsonl")
    portable.validate_dataset(source)
    if meta.get("navigation_label_version") == portable.NAVIGATION_LABEL_VERSION:

        def upgradeable(item):
            episode = read(_source_file(source, f"episodes/{item['episode_id']}/episode.json"))
            return item["task"] == "under_table" or (episode.get("robot_usd") and episode.get("joint_names"))

        if meta.get("training_height_version") == training_labels.VERSION or (
            "training_height_version" not in meta
            and not any(map(upgradeable, read_lines(source / "episodes.jsonl")))
        ):
            raise ValueError("Dataset already has navigation labels")
    if not meta["episode_count"] or meta.get("environment_episode_count") != meta["episode_count"]:
        raise ValueError("Every episode needs an existing environment corridor")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".navigation-", dir=output.parent) as work:
        root = Path(work) / "dataset"
        hashes = meta["files_sha256"]
        # Keep the original digests for all unmodified files. The final validation
        # verifies the copies without resealing a changed source image or state.
        # A verified navigation bundle already contains derived labels. Replace
        # those files only in the temporary copy, never in the original.
        if "navigation_label_version" in meta:
            for item in read_lines(source / "episodes.jsonl"):
                keys = ["navigation_corridor", "navigation_annotations"]
                if item.get("training_height_version") in training_labels.ARCHIVED_VERSIONS:
                    keys = ["training_corridor", "training_annotations"]
                elif "passage_corridor" in item:
                    keys.extend(["passage_corridor", "training_corridor", "training_annotations"])
                for key in keys:
                    _source_file(source, item[key])
                    hashes.pop(item[key])
        for name in hashes:
            path = _source_file(source, name)
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        index = root / "episodes.jsonl"
        if file_hash(index) != hashes["episodes.jsonl"]:
            raise ValueError("Source index changed during copy")
        items = read_lines(index)
        for item in items:
            _add_labels(root, item, hashes)
        index.unlink()
        write_lines(index, items)
        hashes["episodes.jsonl"] = file_hash(index)
        meta["navigation_source_identity"] = meta.pop("identity")
        for key in ("passage_height_version", "passage_height_convention", "passage_episode_count"):
            meta.pop(key, None)
        meta.update(portable.navigation_metadata(items))
        write(root / "metadata.json", seal(meta))
        result = portable.validate_dataset(root)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        root.rename(output)
    return result
