"""Retrofitting portable environment datasets must not alter the source."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from legoscene.navigation.spatial import dataset
from legoscene.navigation.spatial.io import file_hash, read, read_lines, seal, write, write_lines
from legoscene.navigation.spatial.navigation_backfill import backfill_dataset
from test_environment_export import environment_source
from test_navigation_spatial import physical_source


@pytest.fixture
def archive(tmp_path, environment_source):
    """Reproduce the pre-navigation package from the same measured source."""
    src = tmp_path / "original"
    meta = dataset.export_dataset(environment_source[0], src)
    item, = read_lines(src / "episodes.jsonl")
    original_labels = {k: meta["files_sha256"][item[k]] for k in ("navigation_corridor", "navigation_annotations")}
    for key in original_labels:
        name = item.pop(key)
        (src / name).unlink()
        del meta["files_sha256"][name]
    item.pop("training_annotations")
    item.pop("navigation_uncovered_state_count")
    item["training_corridor"] = item["environment_corridor"]
    trajectory = read(src / item["trajectory"])
    trajectory.pop("navigation_label_version")
    write(src / item["trajectory"], trajectory)
    (src / "episodes.jsonl").unlink()
    write_lines(src / "episodes.jsonl", [item])
    for name in (item["trajectory"], "episodes.jsonl"):
        meta["files_sha256"][name] = file_hash(src / name)
    for key in ("identity", "navigation_label_version", "navigation_episode_count"):
        meta.pop(key)
    meta["corridor_convention"] = "Environment labels"
    write(src / "metadata.json", seal(meta))
    assert dataset.validate_dataset(src)["episode_count"] == 1
    return src, original_labels


def test_cli_produces_a_relocatable_independent_copy(archive, tmp_path):
    src, expected_labels = archive
    original = read(src / "metadata.json")
    dest = tmp_path / "new/dataset"
    script = Path(__file__).resolve().parents[2] / "scripts/label_navigation_dataset.py"
    result = subprocess.run([sys.executable, str(script), "--dataset", str(src), "--output", str(dest)],
                            check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["status"] == "valid"
    assert read(src / "metadata.json") == original
    assert dataset.validate_dataset(src)["episode_count"] == 1
    meta = read(dest / "metadata.json")
    assert meta["navigation_source_identity"] == original["identity"]
    assert meta["navigation_episode_count"] == 1
    item, = read_lines(dest / "episodes.jsonl")
    for key, digest in expected_labels.items():
        assert file_hash(dest / item[key]) == digest
    for name, digest in original["files_sha256"].items():
        assert not (src / name).samefile(dest / name)
        if name not in ("episodes.jsonl", item["trajectory"]):
            assert file_hash(dest / name) == digest
    shutil.rmtree(src)
    moved = tmp_path / "moved"
    dest.rename(moved)
    assert dataset.validate_dataset(moved)["status"] == "valid"
    with pytest.raises(ValueError, match="already"):
        backfill_dataset(moved, src)


def test_backfill_does_not_overwrite_or_publish_a_failed_conversion(archive, tmp_path, monkeypatch):
    src, _ = archive
    with pytest.raises(ValueError, match="separate"):
        backfill_dataset(src, src / "copy")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(FileExistsError):
        backfill_dataset(src, out)
    out.rmdir()

    def broken(*args, **kwargs):
        raise ValueError("conversion failed")

    monkeypatch.setattr(dataset, "write_navigation_labels", broken)
    with pytest.raises(ValueError, match="conversion failed"):
        backfill_dataset(src, out)
    assert not out.exists()
    assert not list(tmp_path.glob(".navigation-*"))
    assert dataset.validate_dataset(src)["status"] == "valid"
    with (src / "episodes.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Input changed"):
        backfill_dataset(src, out)
    assert not out.exists()


def test_no_symlink_publication_or_following_input_links(archive, tmp_path):
    src, _ = archive
    out = tmp_path / "out"
    dangling = tmp_path / "uncreated"
    out.symlink_to(dangling, target_is_directory=True)
    with pytest.raises(FileExistsError):
        backfill_dataset(src, out)
    assert out.is_symlink() and not dangling.exists()
    out.unlink()
    original = src / "metadata.backup"
    (src / "metadata.json").rename(original)
    (src / "metadata.json").symlink_to(original)
    with pytest.raises(ValueError, match="Non-canonical"):
        backfill_dataset(src, out)
    assert not out.exists()
