import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from legoscene.assets import AssetCatalog, AssetManifest, AssetRecord
from legoscene.assets import annotation
from legoscene.assets.artvip import write_manifest
from scripts import annotate_artvip


@pytest.fixture
def annotation_cli(tmp_path, monkeypatch):
    metadata = tmp_path / "measured.json"
    output = tmp_path / "prepared.json"
    monkeypatch.setattr(sys, "argv", [
        "annotate_artvip.py", str(metadata), "--output", str(output),
        "--evidence-dir", str(tmp_path / "evidence"),
    ])
    monkeypatch.setattr(annotate_artvip, "OpenAIWrapper", lambda path: object())
    monkeypatch.setattr(annotate_artvip, "require_usd", lambda: (
        SimpleNamespace(ErrorException=RuntimeError), None, None, None,
    ))
    return metadata, output


def measured_record(tmp_path, name, category="unknown"):
    path = tmp_path / ("model_" + name + ".usd")
    path.write_text("source")
    return AssetRecord(
        asset_id=name, usd_path=path.name, display_name=name, category=category,
        content_hash="sha256:" + "a" * 64,
        dimensions_m=(1, 1, 1), dimension_source="MEASURED",
        geometry_metadata={
            "source_prim_path": "/Root", "meters_per_unit": 1, "up_axis": "Z",
            "bbox_min_m": [-.5, -.5, 0], "bbox_max_m": [.5, .5, 1],
            "source_to_canonical": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        },
        checks={"geometry": "PASSED", "dependencies": "PASSED"},
    )


def test_annotation_cli_processes_all_categories_including_unknown(annotation_cli, tmp_path, monkeypatch):
    metadata, output = annotation_cli
    records = [measured_record(tmp_path, "unknown"), measured_record(tmp_path, "desk", "desk")]
    write_manifest(AssetManifest(source_root=str(tmp_path), assets=records), metadata)
    called = []

    def annotate(record, root, llm, evidence_dir):
        called.append(record.asset_id)
        return record.model_copy(update={"annotation_evidence": "saved-evidence"})

    monkeypatch.setattr(annotate_artvip, "annotate_record", annotate)
    annotate_artvip.main()
    assert called == ["unknown", "desk"]
    assert all(record.checks["annotation"] == "PASSED"
               for record in AssetCatalog.from_json(output).records.values())


def test_annotation_cli_saves_failures_and_continues(annotation_cli, tmp_path, monkeypatch):
    metadata, output = annotation_cli
    bad = measured_record(tmp_path, "bad")
    missing = AssetRecord(asset_id="missing", usd_path="model_missing.usd", display_name="missing")
    unresolved = measured_record(tmp_path, "unresolved")
    unresolved.checks["dependencies"] = "FAILED"
    good = measured_record(tmp_path, "good")
    write_manifest(AssetManifest(source_root=str(tmp_path), assets=[bad, missing, unresolved, good]), metadata)
    called = []

    def annotate(record, root, llm, evidence_dir):
        called.append(record.asset_id)
        if record.asset_id == "bad":
            raise ValueError("invalid geometry evidence")
        saved = AssetCatalog.from_json(output)
        assert saved.get("bad").checks["annotation"] == "FAILED"
        return record.model_copy(update={"annotation_evidence": "saved-evidence"})

    monkeypatch.setattr(annotate_artvip, "annotate_record", annotate)
    annotate_artvip.main()
    saved = AssetCatalog.from_json(output)
    assert called == ["bad", "good"]
    assert any("invalid geometry evidence" in issue for issue in saved.get("bad").issues)
    assert saved.get("missing").checks["annotation"] == "NOT_CHECKED"
    assert saved.get("unresolved").checks["annotation"] == "NOT_CHECKED"
    assert saved.get("good").checks["annotation"] == "PASSED"


def test_repeated_full_annotation_reuses_saved_llm_response(annotation_cli, tmp_path, monkeypatch):
    metadata, output = annotation_cli
    write_manifest(AssetManifest(source_root=str(tmp_path), assets=[measured_record(tmp_path, "one")]), metadata)

    class Model:
        model_name = "test-vision"
        calls = 0

        def chat(self, messages):
            self.calls += 1
            return json.dumps({
                "category": "table", "description": "table geometry", "mount": "FLOOR",
                "front_view_id": None, "confidence": .9, "symmetric": True,
                "reason": "symmetric geometry",
            })

    model = Model()
    monkeypatch.setattr(annotate_artvip, "OpenAIWrapper", lambda path: model)
    monkeypatch.setattr(annotation, "mesh_triangles", lambda record, root:
                        np.array([[[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]]]))

    def load_views(record, root, output_dir):
        folder = tmp_path / "previews"
        folder.mkdir(exist_ok=True)
        paths = [folder / f"{view_id}.png" for view_id in "ABCDEF"]
        for path in paths:
            path.write_bytes(b"same preview")
        return paths, {"appearance": "source_materials"}

    monkeypatch.setattr(annotation, "load_render_views", load_views)
    annotate_artvip.main()
    annotate_artvip.main()
    assert model.calls == 1
    assert AssetCatalog.from_json(output).get("one").placement_metadata.mount == "FLOOR"


@pytest.mark.parametrize("option", ["--category", "--asset-id", "--per-category"])
def test_annotation_cli_rejects_selection_options(annotation_cli, monkeypatch, option):
    monkeypatch.setattr(sys, "argv", sys.argv + [option, "desk"])
    with pytest.raises(SystemExit) as exc:
        annotate_artvip.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("llm_config", [None, "config/llm.qwen-8b.json"])
def test_annotation_cli_passes_selected_model_config(annotation_cli, tmp_path, monkeypatch, llm_config):
    metadata, output = annotation_cli
    write_manifest(AssetManifest(source_root=str(tmp_path), assets=[]), metadata)
    if llm_config is not None:
        monkeypatch.setattr(sys, "argv", sys.argv + ["--llm-config", llm_config])
    calls = []
    monkeypatch.setattr(annotate_artvip, "OpenAIWrapper", lambda path: calls.append(path))
    annotate_artvip.main()
    assert calls == [llm_config or "config/llm.json"]
