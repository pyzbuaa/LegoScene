"""Under-table changes apply to training, without modifying recorded physical data."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from test_environment_export import _reseal, environment_source  # noqa: F401
from test_navigation_spatial import physical_source  # noqa: F401
from test_passage_clearance import solid

from legoscene.navigation.locomotion import build_corridor
from legoscene.navigation.spatial.dataset import export_dataset, validate_dataset
from legoscene.navigation.spatial.io import (
    file_hash,
    read,
    read_lines,
    write,
    write_lines,
)
from legoscene.navigation.spatial.physics import validate_recording
from legoscene.navigation.spatial.pipeline import instructions


CAMERA_MOUNT_M = (.36, 0., .055)  # Historical rig used by the archived episode fixture.


def replace_rows(path, rows):
    path.unlink()
    write_lines(path, rows)


@pytest.fixture
def passage_export(environment_source, tmp_path, monkeypatch):  # noqa: F811
    # A short synthetic episode exercises the real physical-record validator,
    # exporter and portable re-reader. Only the USD collider reader is stubbed.
    sources, task = environment_source
    tasks, observations, _ = sources[0]
    recording = observations / "episodes" / task["episode_id"]
    owner = "/World/Table"
    gate = {
        "prim_path": owner,
        "lower_xyz_m": [0.64, -0.6, 0.0],
        "upper_xyz_m": [0.86, 0.6, 0.7],
        "axis": 0,
        "direction": 1,
        "floor_z_m": 0.0,
        "max_root_z_under_m": 0.45,
        "required_exit_clearance_m": 0.1,
        "proxy_clearance_above_m": 0.02,
    }
    task["task"] = "under_table"
    task["route"]["overhead_passage"] = gate
    replace_rows(tasks / "episodes.jsonl", [task])
    report = _reseal(tasks / "sampling_report.json", episodes_sha256=file_hash(tasks / "episodes.jsonl"))
    meta = read(recording / "episode.json")
    meta.update(
        route=task["route"],
        controller_kind="walk_these_ways_go2",
        num_steps=5,
        camera_mount_position_base_m=list(CAMERA_MOUNT_M),
        overhead_contact_report={
            "target_path": "/World/Building/Table",
            "robot_environment_contact_updates": 5,
            "target_contact_steps": 0,
            "max_target_contact_force_n": 0.0,
            "watched_robot_bodies": ["trunk"],
            "target_colliders": ["top"],
        },
    )
    write(recording / "episode.json", meta)
    first, last = read_lines(recording / "steps.jsonl")
    rows = []
    for i, x in enumerate([0.5, 0.66, 0.75, 0.84, 1.0]):
        row = deepcopy(last if i == 4 else first)
        row.update(index=i, time_s=i * 0.02, wtw_behavior_command=[0.0] * 15)
        row["root_state"][0] = x
        if 0 < i < 4:
            for key in ("rgb", "depth", "camera_pose", "camera_intrinsics"):
                row.pop(key)
        else:
            row["camera_pose"]["position_m"] = (np.array(row["root_state"][:3]) + CAMERA_MOUNT_M).tolist()
        rows.append(row)
    replace_rows(recording / "steps.jsonl", rows)
    _, _, frames, annotations = validate_recording(recording, task)
    replace_rows(recording / "frames.jsonl", frames)
    replace_rows(recording / "state_annotations.jsonl", annotations)
    obs = read(observations / "metadata.json")
    for key in obs["episodes"][0]["output_sha256"]:
        obs["episodes"][0]["output_sha256"][key] = file_hash(observations / key)
    _reseal(observations / "metadata.json", tasks_identity=report["identity"], episodes=obs["episodes"])
    lang = tmp_path / "passage_lang"
    instructions(tasks, observations, lang)
    geometry = [
        solid(owner + "/Hulls/board", (0.64, 0.86), (-0.6, 0.6), (0.60, 0.70)),
        solid(owner + "/Hulls/beam", (0.71, 0.79), (-0.6, 0.6), (0.45, 0.50)),
        solid(owner + "/Hulls/leg", (0.72, 0.78), (0.3, 0.42), (0.0, 0.60)),
    ]
    monkeypatch.setattr(build_corridor, "collision_geometry", lambda _: (geometry, []))
    out = tmp_path / "table_dataset"
    meta = export_dataset([(tasks, observations, lang)], out)
    assert meta["passage_episode_count"] == 1
    (item,) = read_lines(out / "episodes.jsonl")
    return out, item, Path(task["scene_usd"])


def test_table_export_trains_only_local_heights_and_preserves_entry_exit(passage_export):
    out, item, scene = passage_export
    assert item["passage_height_count"] == 3 and item["training_uncovered_state_count"] == 0
    assert item["training_corridor"] != item["navigation_corridor"]
    training = read_lines(out / item["training_annotations"])
    original = read_lines(out / item["navigation_annotations"])
    assert [r["height_mask"] for r in training] == [False, True, True, True, False]
    assert [r["height_m"] for r in training[1:4]] == pytest.approx([0.60, 0.45, 0.60])
    assert all(
        r["covered"] and r["root_xyz_m"] == s["root_xyz_m"] for r, s in zip(training, original, strict=True)
    )
    data = read(out / item["training_corridor"])

    def contains(p):
        return any((np.array(c["A"]) @ p <= np.array(c["b"]) + 1e-7).all() for c in data["cells"])

    assert contains([0.75, 0.0, 0.44]) and not contains([0.75, 0.0, 0.46])
    assert contains([0.66, 0.0, 0.59]) and not contains([0.75, 0.35, 0.25])
    scene.unlink()
    assert validate_dataset(out)["status"] == "valid"


def test_modified_training_height_rejected_after_resealing(passage_export):
    out, item, _ = passage_export
    file = out / item["training_annotations"]
    rows = read_lines(file)
    rows[2]["height_m"] = 0.6
    replace_rows(file, rows)
    hashes = read(out / "metadata.json")["files_sha256"]
    hashes[item["training_annotations"]] = file_hash(file)
    _reseal(out / "metadata.json", files_sha256=hashes)
    with pytest.raises(ValueError, match="passage"):
        validate_dataset(out)


def test_previous_passage_archive_can_be_validated_and_upgraded(passage_export, tmp_path):
    from legoscene.navigation.spatial.navigation_backfill import backfill_dataset
    from legoscene.navigation.spatial.navigation_corridor import (
        build_navigation_corridor,
    )
    from legoscene.navigation.spatial.passage_training import (
        compose_training,
        label_passage,
    )

    src, item, _ = passage_export
    owner = "/World/Table"
    geometry, _ = build_corridor.collision_geometry(None)
    nav, rows = build_navigation_corridor(
        read(src / item["environment_corridor"]),
        read_lines(src / item["environment_annotations"]),
        task="under_table",
        version=1,
    )
    passage, _ = label_passage(nav, rows, geometry, owner)
    spec, labels = compose_training(nav, rows, passage, owner)
    for k, obj in (("navigation_corridor", nav), ("training_corridor", spec), ("passage_corridor", passage)):
        write(src / item[k], obj)
    replace_rows(src / item["training_annotations"], labels)
    replace_rows(src / item["navigation_annotations"], rows)
    trajectory = read(src / item["trajectory"])
    trajectory.pop("training_height_version")
    trajectory.update(navigation_label_version=1, passage_height_version=1)
    write(src / item["trajectory"], trajectory)
    item.pop("training_height_version")
    item.pop("training_height_count")
    replace_rows(src / "episodes.jsonl", [item])
    meta = read(src / "metadata.json")
    for k in (
        "identity",
        "motion_episode_count",
        "training_episode_count",
        "training_height_version",
        "training_height_convention",
    ):
        meta.pop(k)
    meta.update(navigation_label_version=1, passage_height_version=1)
    meta["files_sha256"] = {k: file_hash(src / k) for k in meta["files_sha256"]}
    from legoscene.navigation.spatial.io import seal

    write(src / "metadata.json", seal(meta))
    assert validate_dataset(src)["status"] == "valid"
    dst = tmp_path / "integrated"
    assert backfill_dataset(src, dst)["status"] == "valid"
    assert read(dst / "metadata.json")["training_height_version"] == 7
    assert read(src / "metadata.json")["passage_height_version"] == 1


def test_thin_table_triangle_requires_actual_convex_support():
    import shapely as sh
    from legoscene.navigation.spatial.passage_clearance import _prism
    from legoscene.navigation.spatial.passage_training import _opening_support

    # Native office table. An exact shared boundary can leave the overlay of
    # this positive-area triangle and its parent with zero computed area.
    polygon = sh.Polygon([[13.892785902, 9.697951832], [14.854860776, 9.697951832],
                          [14.854860776, 9.985838726], [13.892785902, 10.104067668]])
    xy = np.array([[14.389093112859815, 10.043076701462269],
                   [14.854860776, 9.98583872540172], [14.854860776, 9.985838726]])
    parent = dict(_prism(polygon, np.array([0., 0., .4]), 0.), environment_cell_id="office")
    for roof, expected in [(.485, None), (.35, "office")]:
        piece = _prism(sh.Polygon(xy), np.array([0., 0., roof]), 0.)
        frozen = deepcopy(piece)
        result = _opening_support(piece, [(parent, polygon)])
        assert result == {"environment_cell_ids": ["office"], "environment_cell_id": expected}
        assert piece == frozen
    # Do not grow a footprint towards an adjacent sliver or accept a boundary line.
    outside = _prism(sh.Polygon(xy + [0., 2.e-9]), np.array([0., 0., .35]), 0.)
    with pytest.raises(ValueError, match="Missing passage support"):
        _opening_support(outside, [(parent, polygon)])
    line = dict(piece, footprint_xy_m=[[14., 9.8], [14.1, 9.8], [14.2, 9.8]])
    with pytest.raises(ValueError, match="Missing passage support"):
        _opening_support(line, [(parent, polygon)])
