import json
from pathlib import Path

import numpy as np
import pytest

from legoscene.assets import AssetManifest
from legoscene.assets.artvip import write_manifest
from legoscene.assets.features import extract_features, load_features
from test_asset_views import rendered_asset


class FakeEncoder:
    metadata = {"clip_model": "test-clip", "sbert_model": "test-sbert"}

    def encode_images(self, paths, batch_size):
        return np.asarray([[1., 0., 0.] for _ in paths], dtype=np.float32)

    def encode_texts(self, texts, batch_size):
        return np.asarray([[.2, .8] for _ in texts], dtype=np.float32)


def feature_input(rendered_asset):
    record, root, evidence_dir, folder = rendered_asset
    record.description = "  Mesh-backed   chair. "
    record.category = "office chair"
    record.checks["annotation"] = "PASSED"
    record.annotation_evidence = str(folder / "annotation.json")
    (folder / "annotation.json").write_text('{}')
    # Image identity does not include category or description.
    identity_path = folder / "render.json"
    info = json.loads(identity_path.read_text())
    info["identity"]["asset_id"] = record.asset_id
    identity_path.write_text(json.dumps(info))
    metadata = write_manifest(AssetManifest(source_root=str(root), assets=[record]), root / "prepared.json")
    return metadata, root, evidence_dir, record


def test_features_keep_six_views_id_and_text_aligned(rendered_asset):
    metadata, root, evidence_dir, record = feature_input(rendered_asset)
    output = root / "features"
    result = extract_features(metadata, output, evidence_dir=evidence_dir, encoder=FakeEncoder())
    arrays, manifest = load_features(output)
    assert result["indexed"] == 1
    assert arrays["asset_ids"].tolist() == [record.asset_id]
    assert arrays["image_features"].shape == (1, 6, 3)
    assert arrays["text_features"].shape == (1, 2)
    assert arrays["image_features"].dtype == np.float32
    assert manifest["assets"][0]["text"] == "office chair. Mesh-backed chair."
    assert [entry["id"] for entry in manifest["assets"][0]["images"]] == list("ABCDEF")
    assert np.array_equal(arrays["text_features"][0], np.array([.2, .8], dtype=np.float32))
    assert (root / "prepared.json").is_file()


def test_unready_records_are_reported_and_not_encoded(rendered_asset):
    metadata, root, evidence_dir, record = feature_input(rendered_asset)
    pending = record.model_copy(update={"asset_id": "unready", "checks": {"geometry": "FAILED"}})
    write_manifest(AssetManifest(source_root=str(root), assets=[pending, record]), metadata)
    extract_features(metadata, root / "features", evidence_dir=evidence_dir, encoder=FakeEncoder())
    arrays, manifest = load_features(root / "features")
    assert arrays["asset_ids"].tolist() == [record.asset_id]
    assert manifest["skipped"][0]["asset_id"] == "unready"


def test_changed_render_prevents_publishing_an_index(rendered_asset):
    metadata, root, evidence_dir, record = feature_input(rendered_asset)
    (Path(evidence_dir) / record.content_hash.removeprefix("sha256:") / "v2/B.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed render"):
        extract_features(metadata, root / "features", evidence_dir=evidence_dir, encoder=FakeEncoder())
    assert not (root / "features/artvip.features.json").exists()


@pytest.mark.parametrize("failure", ["nan", "wrong_count", "zero"])
def test_bad_embeddings_are_rejected(rendered_asset, failure):
    metadata, root, evidence_dir, record = feature_input(rendered_asset)
    class BadEncoder(FakeEncoder):
        def encode_images(self, paths, batch_size):
            value = super().encode_images(paths, batch_size)
            if failure == "nan":
                value[0, 0] = np.nan
            elif failure == "wrong_count":
                value = value[:1]
            else:
                value[:] = 0
            return value
    with pytest.raises(ValueError):
        extract_features(metadata, root / "features", evidence_dir=evidence_dir, encoder=BadEncoder())
    assert not (root / "features/artvip.features.json").exists()


def test_modified_index_is_detected(rendered_asset):
    metadata, root, evidence_dir, record = feature_input(rendered_asset)
    output = root / "features"
    extract_features(metadata, output, evidence_dir=evidence_dir, encoder=FakeEncoder())
    (output / "artvip.features.npz").write_bytes(b"broken archive")
    with pytest.raises(ValueError, match="checksum"):
        load_features(output)


def test_manifest_id_mismatch_is_rejected(rendered_asset):
    metadata, root, evidence_dir, record = feature_input(rendered_asset)
    output = root / "features"
    extract_features(metadata, output, evidence_dir=evidence_dir, encoder=FakeEncoder())
    path = output / "artvip.features.json"
    manifest = json.loads(path.read_text())
    manifest["assets"][0]["asset_id"] = "different-asset"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="asset IDs"):
        load_features(output)


def test_nonfinite_text_embeddings_are_rejected(rendered_asset):
    metadata, root, evidence_dir, record = feature_input(rendered_asset)
    class BadTextEncoder(FakeEncoder):
        def encode_texts(self, texts, batch_size):
            return np.full((len(texts), 2), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        extract_features(metadata, root / "features", evidence_dir=evidence_dir, encoder=BadTextEncoder())
