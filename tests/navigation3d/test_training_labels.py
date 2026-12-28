"""Round-trip validation across the exporter, offline upgrade and portable reader."""

import numpy as np
import pytest
from test_environment_export import _reseal, environment_source  # noqa: F401
from test_navigation_corridor import build, prism
from test_navigation_spatial import physical_source  # noqa: F401

from legoscene.navigation.spatial import adaptive_envelope, dataset
from legoscene.navigation.spatial.io import (
    file_hash,
    read,
    read_lines,
    seal,
    write,
    write_lines,
)
from legoscene.navigation.spatial.navigation_backfill import backfill_dataset
from legoscene.navigation.spatial.navigation_corridor import build_navigation_corridor
from legoscene.navigation.spatial.pipeline import instructions


@pytest.fixture
def posed(environment_source, monkeypatch, tmp_path):  # noqa: F811
    sources, task = environment_source
    tasks, obs, _ = sources[0]
    folder = obs / "episodes" / task["episode_id"]
    episode = read(folder / "episode.json")
    robot = tmp_path / "robot.usda"
    robot.write_text("#usda 1.0\n")
    episode.update(robot_usd=str(robot), joint_names=[f"joint{i}" for i in range(12)])
    write(folder / "episode.json", episode)
    meta = read(obs / "metadata.json")
    name = str((folder / "episode.json").relative_to(obs))
    meta["episodes"][0]["output_sha256"][name] = file_hash(folder / "episode.json")
    _reseal(obs / "metadata.json", episodes=meta["episodes"])
    lang = tmp_path / "posed_language"
    instructions(tasks, obs, lang)

    def measure(asset, joints, records, tangents):
        assert asset == str(robot) and len(joints) == 12
        assert len(records) == len(tangents) == 2
        return [
            {
                "front_m": 0.28,
                "rear_m": 0.28,
                "left_m": 0.2,
                "right_m": 0.2,
                "above_m": 0.1,
                "below_m": 0.39,
            }
        ] * 2

    monkeypatch.setattr(adaptive_envelope, "measure_envelopes", measure)
    return [(tasks, obs, lang)], robot


def test_integrated_export_survives_asset_removal_and_rejects_motion_tampering(posed, tmp_path):
    sources, robot = posed
    out = tmp_path / "output"
    meta = dataset.export_dataset(sources, out)
    assert meta["motion_episode_count"] == meta["training_episode_count"] == 1
    (item,) = read_lines(out / "episodes.jsonl")
    assert item["training_height_count"] == 2
    assert item["training_corridor"] != item["navigation_corridor"]
    states = read_lines(out / item["training_annotations"])
    assert all(r["height_m"] == pytest.approx(0.60) and r["height_mask"] for r in states)
    assert all(r["left_clearance_m"] == pytest.approx(0.35) for r in states)
    robot.unlink()
    assert dataset.validate_dataset(out)["status"] == "valid"
    path = out / item["motion_envelopes"]
    evidence = read(path)
    evidence.pop("identity")
    evidence["envelopes"][0]["above_m"] = 0.3
    write(path, seal(evidence))
    meta["files_sha256"][item["motion_envelopes"]] = file_hash(path)
    _reseal(out / "metadata.json", files_sha256=meta["files_sha256"])
    with pytest.raises(ValueError, match="motion training"):
        dataset.validate_dataset(out)


@pytest.mark.parametrize("version", [1, 2])
def test_v1_and_v2_upgrade_preserves_records(posed, tmp_path, version):
    sources, _ = posed
    src, out = tmp_path / "src", tmp_path / "out"
    meta = dataset.export_dataset(sources, src)
    (item,) = read_lines(src / "episodes.jsonl")
    frozen = file_hash(src / item["states"])
    for key in ("motion_envelopes", "training_corridor", "training_annotations"):
        (src / item.pop(key)).unlink()
    for key in (
        "training_height_count",
        "training_uncovered_state_count",
        "training_height_version",
    ):
        item.pop(key)
    item.update(
        training_annotations=item["navigation_annotations"],
        training_corridor=item["navigation_corridor"],
    )
    nav, rows = build_navigation_corridor(
        read(src / item["environment_corridor"]),
        read_lines(src / item["environment_annotations"]),
        task=item["task"],
        version=version,
    )
    write(src / item["navigation_corridor"], nav)
    for name, values in (
        (item["navigation_annotations"], rows),
        ("episodes.jsonl", [item]),
    ):
        (src / name).unlink()
        write_lines(src / name, values)
    trajectory = read(src / item["trajectory"])
    trajectory.pop("training_height_version")
    trajectory.update(navigation_label_version=version)
    write(src / item["trajectory"], trajectory)
    for key in (
        "identity",
        "training_episode_count",
        "motion_episode_count",
        "training_height_version",
        "passage_episode_count",
        "training_height_convention",
    ):
        meta.pop(key)
    meta.update(
        navigation_label_version=version,
        files_sha256={
            str(p.relative_to(src)): file_hash(p)
            for p in src.rglob("*")
            if p.is_file() and p != src / "metadata.json"
        },
    )
    write(src / "metadata.json", seal(meta))
    before = file_hash(src / "metadata.json")
    assert backfill_dataset(src, out)["status"] == "valid"
    assert file_hash(src / "metadata.json") == before
    assert file_hash(out / item["states"]) == frozen
    assert read(out / "metadata.json")["training_episode_count"] == 1
    with pytest.raises(ValueError, match="already"):
        backfill_dataset(out, tmp_path / "duplicate")


def test_missing_recorded_robot_never_silently_substituted(posed, tmp_path):
    sources, robot = posed
    robot.unlink()
    with pytest.raises(FileNotFoundError, match="recorded Go2"):
        dataset.export_dataset(sources, tmp_path / "out")


def test_v2_connected_asymmetric_opening_and_local_low_region():
    p = np.linspace([0.0, 0.0, 0.27], [0.40, 0.0, 0.27], 21)
    spec, rows = build(p, prism(y=(-0.25, 0.84), height=0.5))
    assert all(s["width_mode"] == "opening" and s["kind"] == "low_clearance" for s in spec["segments"])
    assert all(
        r["left_clearance_m"] == pytest.approx(0.84) and r["right_clearance_m"] == pytest.approx(0.25)
        for r in rows
    )
    assert all(c["width_m"] == pytest.approx(1.09) for c in spec["cells"])


@pytest.mark.parametrize(("old_version", "old_height"), [(1, 0.52), (2, 0.60), (3, 0.60), (4, 0.60), (5, 0.60), (6, 0.60)])
def test_archived_training_can_be_upgraded_without_assets(posed, tmp_path, monkeypatch, old_version, old_height):
    from legoscene.navigation.spatial import training_labels

    sources, robot = posed
    src, dst = tmp_path / "old", tmp_path / "new"
    compose = training_labels._compose

    def original(*args, **kwargs):
        return compose(*args, **{**kwargs, "version": old_version})

    with monkeypatch.context() as saved:
        saved.setattr(training_labels, "_compose", original)
        dataset.export_dataset(sources, src)
    robot.unlink()
    assert dataset.validate_dataset(src)["status"] == "valid"
    before = read(src / "metadata.json")
    assert before["training_height_version"] == old_version
    assert backfill_dataset(src, dst)["status"] == "valid"
    assert read(src / "metadata.json") == before
    after = read(dst / "metadata.json")
    assert after["training_height_version"] == 7
    (old,) = read_lines(src / "episodes.jsonl")
    (new,) = read_lines(dst / "episodes.jsonl")
    assert new["training_height_version"] == 7
    assert read_lines(src / old["training_annotations"])[0]["height_m"] == pytest.approx(old_height)
    assert read_lines(dst / new["training_annotations"])[0]["height_m"] == pytest.approx(0.60)
    for field in ("motion_envelopes", "environment_corridor", "navigation_corridor", "states", "frames"):
        assert before["files_sha256"][old[field]] == after["files_sha256"][new[field]]
    with pytest.raises(ValueError, match="already"):
        backfill_dataset(dst, tmp_path / "duplicate")
