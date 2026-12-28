"""Navigation targets, environment space and physical records survive export independently."""

import shutil

import numpy as np
import pytest

from legoscene.navigation.spatial.dataset import (
    NAVIGATION_LABEL_VERSION, export_dataset, validate_dataset, write_environment_labels,
)
from legoscene.navigation.spatial.io import file_hash, read, read_lines, seal, write, write_lines
from legoscene.navigation.spatial.pipeline import instructions
from legoscene.navigation.spatial.surface_graph import Supports
from test_navigation_spatial import physical_source
from test_navigation_surface import surface


def _reseal(path, **fields):
    data = read(path)
    data.pop("identity")
    data.update(fields)
    write(path, seal(data))
    return read(path)


@pytest.fixture
def environment_source(physical_source, tmp_path):
    from legoscene.navigation.spatial.environment import EnvironmentBuilder

    tasks, observations, _ = physical_source["sources"][0]
    task = physical_source["task"]
    execution = task["corridor"]
    floor = surface("/Walk/Ground", -1.0, 2.0, -2.0, 2.0, 0.0)
    supports = Supports([floor], ["/Walk/*"], 0.3)
    task["environment_corridor"] = EnvironmentBuilder(supports, [floor]).build(
        np.array(task["route"]["waypoints"]),
        scene_composition_sha256=execution["scene_composition_sha256"],
        route_waypoints_sha256=execution["route_waypoints_sha256"],
    )
    (tasks / "episodes.jsonl").unlink()
    write_lines(tasks / "episodes.jsonl", [task])
    report = _reseal(tasks / "sampling_report.json", episodes_sha256=file_hash(tasks / "episodes.jsonl"))
    _reseal(observations / "metadata.json", tasks_identity=report["identity"])
    labels = tmp_path / "labels"
    instructions(tasks, observations, labels)
    return [(tasks, observations, labels)], task


def _check_navigation(output, item):
    assert item["training_corridor"] == item["navigation_corridor"] != item["environment_corridor"]
    assert item["training_annotations"] == item["navigation_annotations"] != item["environment_annotations"]
    assert item["navigation_uncovered_state_count"] == 0
    nav = read(output / item["training_corridor"])
    assert nav["cells"] and nav["segments"]
    cell_ids = {cell["id"] for cell in nav["cells"]}
    rows = read_lines(output / item["training_annotations"])
    assert len(rows) == item["state_count"]
    assert rows[0]["progress_m"] == 0 and rows[-1]["progress_m"] == pytest.approx(.5)
    for frame in read_lines(output / item["frames"]):
        row = rows[frame["state_index"]]
        assert row["state_index"] == frame["state_index"] and row["time_s"] == frame["time_s"]
        assert row["root_xyz_m"] == frame["body_state"][:3]
        assert row["covered"] and row["containing_cell_ids"]
        assert set(row["containing_cell_ids"]) <= cell_ids
        assert 0 <= row["segment_index"] < len(nav["segments"])
        np.testing.assert_allclose(row["tangent_xy"], [1., 0.], atol=1e-8)


def test_portable_export_keeps_environment_and_execution_distinct(environment_source, tmp_path):
    sources, task = environment_source
    output = tmp_path / "dataset"
    meta = export_dataset(sources, output)
    assert meta["environment_episode_count"] == meta["navigation_episode_count"] == 1
    assert meta["navigation_label_version"] == NAVIGATION_LABEL_VERSION
    (item,) = read_lines(output / "episodes.jsonl")
    assert item["execution_corridor"] == item["corridor"]
    _check_navigation(output, item)
    assert item["environment_corridor"] != item["execution_corridor"]
    assert read(output / item["environment_corridor"]) == task["environment_corridor"]
    assert read(output / item["execution_corridor"]) == task["corridor"]
    rows = read_lines(output / item["environment_annotations"])
    assert item["environment_uncovered_state_count"] == 0
    assert len(rows) == item["state_count"]
    for frame in read_lines(output / item["frames"]):
        label = rows[frame["state_index"]]
        assert label["time_s"] == frame["time_s"] and label["covered"]
        assert label["root_xyz_m"] == frame["body_state"][:3]
        assert label["containing_cell_ids"]
    moved = tmp_path / "relocated"
    shutil.move(output, moved)
    for folder in sources[0]:
        shutil.rmtree(folder)
    (tmp_path / "scene.usda").unlink()
    assert validate_dataset(moved)["episode_count"] == 1


@pytest.mark.parametrize("changed", [
    "training_annotations", "navigation_annotations", "navigation_corridor",
    "navigation_uncovered_state_count", "annotation_time", "direction", "index_type", "geometry", "missing_hash",
])
def test_navigation_labels_rebuilt_even_with_resealed_hashes(environment_source, tmp_path, changed):
    output = tmp_path / "dataset"
    meta = export_dataset(environment_source[0], output)
    item, = read_lines(output / "episodes.jsonl")
    hashes = meta["files_sha256"]
    if changed == "missing_hash":
        hashes.pop(item["navigation_annotations"])
    elif changed == "geometry":
        name = item["navigation_corridor"]
        spec = read(output / name)
        spec["cells"][0]["id"] = "forged"
        _reseal(output / name, cells=spec["cells"])
        hashes[name] = file_hash(output / name)
    elif changed in ("annotation_time", "direction", "index_type"):
        name = item["navigation_annotations"]
        labels = read_lines(output / name)
        if changed == "annotation_time":
            labels[0]["time_s"] = labels[1]["time_s"]
        elif changed == "index_type":
            labels[0]["state_index"] = False
        else:
            labels[0]["tangent_xy"] = [-1., 0.]
        (output / name).unlink()
        write_lines(output / name, labels)
        hashes[name] = file_hash(output / name)
    else:
        if changed == "navigation_uncovered_state_count":
            item[changed] = 1
        elif changed == "navigation_corridor":
            item[changed] = item["environment_corridor"]
        else:
            item[changed] = item["environment_annotations"]
        (output / "episodes.jsonl").unlink()
        write_lines(output / "episodes.jsonl", [item])
        hashes["episodes.jsonl"] = file_hash(output / "episodes.jsonl")
    _reseal(output / "metadata.json", files_sha256=hashes)
    with pytest.raises(ValueError, match="(?i)navigation"):
        validate_dataset(output)


@pytest.mark.parametrize("strip_version", [False, True])
def test_dropping_all_navigation_files_cannot_silently_downgrade_a_new_export(
        environment_source, tmp_path, strip_version):
    output = tmp_path / "dataset"
    meta = export_dataset(environment_source[0], output)
    item, = read_lines(output / "episodes.jsonl")
    for key in ("navigation_corridor", "navigation_annotations"):
        name = item.pop(key)
        (output / name).unlink()
        del meta["files_sha256"][name]
    item["training_corridor"] = item["environment_corridor"]
    item.pop("training_annotations")
    item.pop("navigation_uncovered_state_count")
    (output / "episodes.jsonl").unlink()
    write_lines(output / "episodes.jsonl", [item])
    meta["files_sha256"]["episodes.jsonl"] = file_hash(output / "episodes.jsonl")
    meta.pop("identity")
    if strip_version:
        meta.pop("navigation_episode_count")
        meta.pop("navigation_label_version")
    write(output / "metadata.json", seal(meta))
    with pytest.raises(ValueError, match="(?i)navigation"):
        validate_dataset(output)


def test_uncovered_states_are_counted_without_nearest_cell_substitution(environment_source, tmp_path):
    _, task = environment_source
    labels = write_environment_labels(
        tmp_path,
        task["environment_corridor"],
        [
            {"time_s": 0.0, "root_state": [0.5, 0.0, 0.4]},
            {"time_s": 0.02, "root_state": [45.0, 40.0, 0.4]},
        ],
    )
    assert labels["environment_uncovered_state_count"] == 1
    first, missing = read_lines(tmp_path / labels["environment_annotations"])
    assert first["covered"] and first["containing_cell_ids"]
    assert missing["state_index"] == 1 and not missing["covered"] and missing["containing_cell_ids"] == []


@pytest.mark.parametrize(
    "changed", ["environment_annotations", "training_corridor", "environment_uncovered_state_count"]
)
def test_resealed_but_incorrect_environment_labels_are_rejected(environment_source, tmp_path, changed):
    sources, _ = environment_source
    output = tmp_path / "dataset"
    meta = export_dataset(sources, output)
    (item,) = read_lines(output / "episodes.jsonl")
    if changed == "environment_annotations":
        path = output / item[changed]
        records = read_lines(path)
        records[0]["time_s"] = 1.0
        path.unlink()
        write_lines(path, records)
    else:
        path = output / "episodes.jsonl"
        item[changed] = item["execution_corridor"] if changed == "training_corridor" else 123
        path.unlink()
        write_lines(path, [item])
    meta["files_sha256"][str(path.relative_to(output))] = file_hash(path)
    _reseal(output / "metadata.json", files_sha256=meta["files_sha256"])
    with pytest.raises(ValueError, match="(?i)environment"):
        validate_dataset(output)


@pytest.mark.parametrize("field", ["scene_composition_sha256", "route_waypoints_sha256"])
def test_environment_labels_cannot_be_attached_to_another_scene_or_route(environment_source, tmp_path, field):
    sources, _ = environment_source
    output = tmp_path / "dataset"
    meta = export_dataset(sources, output)
    (item,) = read_lines(output / "episodes.jsonl")
    path = output / item["environment_corridor"]
    spec = read(path)
    spec[field] = "0" * 64
    write(path, spec)
    meta["files_sha256"][item["environment_corridor"]] = file_hash(path)
    _reseal(output / "metadata.json", files_sha256=meta["files_sha256"])
    with pytest.raises(ValueError, match=field):
        validate_dataset(output)


def test_retrofit_matches_environment_only_generation_and_preserves_source(physical_source, tmp_path):
    from legoscene.navigation.spatial.environment import EnvironmentBuilder
    from legoscene.navigation.spatial.environment_labels import from_ground_path, label_datasets

    data = tmp_path / "dataset"
    meta = export_dataset(physical_source["sources"], data)
    task = physical_source["task"]
    floor = surface("/Walk/Ground", -1.0, 2.0, -2.0, 2.0, 0.0)
    builder = EnvironmentBuilder(Supports([floor], ["/Walk/*"], 0.3), [floor])
    digest = task["corridor"]["scene_composition_sha256"]
    spec = from_ground_path(builder, digest, task["route"]["waypoints"], tmp_path / "geometry")
    out = tmp_path / "labels"
    summary = label_datasets(builder, digest, [data], out)
    (row,) = read_lines(out / "episodes.jsonl")
    assert summary["episode_count"] == 1 and summary["state_count"] == 2
    assert summary["environment_uncovered_state_count"] == 0
    assert spec == read(out / row["environment_corridor"])
    assert read(out / row["training_corridor"])["environment_identity"] == spec["identity"]
    assert row["training_annotations"] == row["navigation_annotations"]
    assert summary["navigation_uncovered_state_count"] == 0
    assert row["training_corridor"] != row["execution_corridor"]
    assert not list(out.rglob("*.png")) and not list(out.rglob("*.npy"))
    assert validate_dataset(data)["episode_count"] == 1
    assert row["source_identity"] == meta["identity"] == read(data / "metadata.json")["identity"]
    with pytest.raises(ValueError, match="separate"):
        label_datasets(builder, digest, [data], data / "bad")
    with pytest.raises(ValueError, match="mismatched"):
        label_datasets(builder, "1" * 64, [data], tmp_path / "wrong_scene")
    with open(row["source_states"], "a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Source data changed"):
        label_datasets(builder, digest, [data], tmp_path / "changed_source")


def test_environment_task_ground_path_cannot_be_substituted(environment_source):
    from legoscene.navigation.spatial.pipeline import load_tasks

    sources, task = environment_source
    root = sources[0][0]
    task["navigation_source"] = {"corridor_ground_path_xyz_m": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]}
    (root / "episodes.jsonl").unlink()
    write_lines(root / "episodes.jsonl", [task])
    _reseal(root / "sampling_report.json", episodes_sha256=file_hash(root / "episodes.jsonl"))
    with pytest.raises(ValueError, match="ground path"):
        load_tasks(root)


def test_environment_only_physical_export(physical_source, tmp_path):
    from legoscene.navigation.spatial.environment import EnvironmentBuilder, locate_environment
    from legoscene.navigation.spatial.physics import validate_recording

    task = physical_source["task"]
    tasks, observations, _ = physical_source["sources"][0]
    recording = physical_source["episode"]
    old = task.pop("corridor")
    task["route"]["environment_margin_m"] = .05
    floor = surface("/Walk/Ground", -1.0, 2.0, -2.0, 2.0, 0.0)
    builder = EnvironmentBuilder(Supports([floor], ["/Walk/*"], .3), [floor])
    spec = builder.build(task["route"]["waypoints"],
                         scene_composition_sha256=old["scene_composition_sha256"],
                         route_waypoints_sha256=old["route_waypoints_sha256"],
                         scene_layers_sha256=old["scene_layers_sha256"])
    task["environment_corridor"] = spec
    task["planned_cell_path"] = [cell["id"] for cell in spec["cells"]]
    (tasks / "episodes.jsonl").unlink()
    write_lines(tasks / "episodes.jsonl", [task])
    report = _reseal(tasks / "sampling_report.json",
                     episodes_sha256=file_hash(tasks / "episodes.jsonl"),
                     training_corridor="environment_corridor")
    meta = read(recording / "episode.json")
    meta.pop("safety_corridor")
    meta.update(route=task["route"], environment_corridor=spec, environment_margin_m=.05)
    write(recording / "episode.json", meta)
    (recording / "corridor.json").unlink()
    write(recording / "environment_corridor.json", spec)
    rows = read_lines(recording / "steps.jsonl")
    for row in rows:
        ids = locate_environment(spec, [row["root_state"][:3]])[0]
        row["corridor"] = dict(cell_id=ids[0], containing_cell_ids=ids, inside=True,
                               status="ok", filtered=False, root_slack_m=.3, edge_margin_m=.05,
                               foot_support_margins_m=[.3]*4)
        row["foot_xyz_m"] = [[row["root_state"][0], 0., .02]]*4
    (recording / "steps.jsonl").unlink()
    write_lines(recording / "steps.jsonl", rows)
    _, _, frames, annotations = validate_recording(recording, task)
    for name, data in (("frames.jsonl", frames), ("state_annotations.jsonl", annotations)):
        (recording / name).unlink()
        write_lines(recording / name, data)
    obs = read(observations / "metadata.json")
    paths = ["episode.json", "environment_corridor.json", "steps.jsonl", "frames.jsonl", "state_annotations.jsonl"]
    obs["episodes"][0]["output_sha256"] = {
        str((recording / name).relative_to(observations)): file_hash(recording / name) for name in paths
    }
    _reseal(observations / "metadata.json", tasks_identity=report["identity"], episodes=obs["episodes"])
    labels = tmp_path / "new_instructions"
    instructions(tasks, observations, labels)
    output = tmp_path / "environment_dataset"
    export_dataset([(tasks, observations, labels)], output)
    (item,) = read_lines(output / "episodes.jsonl")
    assert item["corridor"] == item["environment_corridor"]
    assert read(output / item["corridor"]) == spec
    _check_navigation(output, item)
    assert "execution_corridor" not in item and not list(output.rglob("corridor.json"))
    assert item["environment_uncovered_state_count"] == 0
    assert validate_dataset(output)["status"] == "valid"
