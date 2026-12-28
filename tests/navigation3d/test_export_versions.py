"""The export CLI must choose a single format before touching a destination."""
import json
import sys

import pytest

from legoscene.navigation.spatial import cli, dataset
from legoscene.navigation.spatial.pipeline import TASK_SCHEMA


def manifest(folder, schema, name="metadata.json"):
    folder.mkdir()
    (folder / name).write_text(json.dumps({"schema_version": schema}))
    return str(folder)


def invoke(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["export_navigation3d_dataset.py", *args])
    cli.main("export")


@pytest.mark.parametrize("schema", [None, "legoscene.vln_dataset.3d.v99", "legoscene.navigation_tasks.v2"])
def test_unknown_or_wrong_manifest_rejected(tmp_path, monkeypatch, capsys, schema):
    root = manifest(tmp_path / "bad", schema)
    with pytest.raises(SystemExit, match="2"):
        invoke(monkeypatch, "--verify", root)
    assert "schema_version" in capsys.readouterr().err


def test_invalid_spatial_identity_is_never_retried_as_legacy(tmp_path, monkeypatch):
    root = manifest(tmp_path / "bad", dataset.SCHEMA)
    with pytest.raises(ValueError, match="Invalid legoscene.vln_dataset.3d.v1 identity"):
        invoke(monkeypatch, "--verify", root)


def test_spatial_flag_rejects_legacy_data(tmp_path, monkeypatch, capsys):
    root = manifest(tmp_path / "old", "legoscene.vln_dataset.v1")
    with pytest.raises(SystemExit, match="2"):
        invoke(monkeypatch, "--spatial", "--verify", root)
    assert "--spatial requires 3-D" in capsys.readouterr().err


def test_legacy_and_spatial_exports_cannot_be_mixed(tmp_path, monkeypatch, capsys):
    old = manifest(tmp_path / "old", "legoscene.navigation_tasks.v2", "sampling_report.json")
    new = manifest(tmp_path / "new", TASK_SCHEMA, "sampling_report.json")
    out = tmp_path / "output"
    with pytest.raises(SystemExit, match="2"):
        invoke(monkeypatch, "--source", old, "obs", "inst", "--source", new, "obs", "inst", "--output", str(out))
    assert "Cannot combine" in capsys.readouterr().err
    assert not out.exists()


def test_spatial_export_remains_default_for_spatial_tasks(tmp_path, monkeypatch, capsys):
    tasks = manifest(tmp_path / "tasks", TASK_SCHEMA, "sampling_report.json")
    out = str(tmp_path / "output")

    def export(sources, dest, *, splits):
        assert sources == [[tasks, "obs", "inst"]] and dest == out and splits is None
        return {"schema_version": dataset.SCHEMA, "files_sha256": {"omitted": "digest"}}

    monkeypatch.setattr(dataset, "export_dataset", export)
    invoke(monkeypatch, "--source", tasks, "obs", "inst", "--output", out)
    assert json.loads(capsys.readouterr().out) == {"schema_version": dataset.SCHEMA}
