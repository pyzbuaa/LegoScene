import ast
import json
import os
from pathlib import Path

import numpy as np
import pytest

from legoscene.assets import AssetCatalog, AssetManifest, AssetQuery, AssetRecord
from legoscene.assets.artvip import file_hash, write_manifest
from legoscene.assets.features import CLIP_MODEL, CLIP_PRETRAINED, FEATURE_SCHEMA, SBERT_MODEL
from legoscene.assets.retrieval import MansionRetriever


MODELS = {"clip_model": CLIP_MODEL, "clip_pretrained": CLIP_PRETRAINED,
          "sbert_model": SBERT_MODEL, "clip_checkpoint_sha256": "test-clip",
          "sbert_weights_sha256": "test-sbert", "clip_preprocess": {"size": [224, 224]}}


class QueryEncoder:
    metadata = MODELS

    def __init__(self):
        self.queries = []

    def encode_queries(self, texts):
        self.queries.extend(texts)
        return np.array([[1., 0.]] * len(texts), dtype=np.float32), np.array([[1., 0.]] * len(texts), dtype=np.float32)


def write_index(root, records, images, texts):
    metadata = write_manifest(AssetManifest(source_root=str(root), assets=records), root / "prepared.json")
    folder = root / "features"
    folder.mkdir(exist_ok=True)
    archive = folder / "artvip.features.npz"
    np.savez_compressed(archive, asset_ids=np.array([r.asset_id for r in records]),
                        image_features=np.asarray(images, dtype=np.float32), text_features=np.asarray(texts, dtype=np.float32))
    manifest = {"schema_version": FEATURE_SCHEMA, "source_metadata_sha256": file_hash(metadata),
                "models": MODELS, "features_file": archive.name, "features_sha256": file_hash(archive),
                "view_order": list("ABCDEF"), "indexed": len(records),
                "image_shape": list(np.shape(images)), "text_shape": list(np.shape(texts)),
                "assets": [{"asset_id": r.asset_id, "content_hash": r.content_hash,
                            "text": f"{r.category}. {' '.join(r.description.split())}"} for r in records]}
    (folder / "artvip.features.json").write_text(json.dumps(manifest))
    return AssetCatalog.from_json(metadata), metadata, folder


@pytest.fixture
def index(tmp_path):
    records = []
    for name, size, mount in (("a", (1., 1., 1.), "FLOOR"), ("b", (2., 1., 1.), "FLOOR"), ("c", (1., 1., 1.), "WALL")):
        records.append(AssetRecord(
            asset_id=name, usd_path=f"{name}.usd", display_name=name, category="chair", description="mesh seat",
            dimensions_m=size, dimension_source="MEASURED", annotation_evidence="test",
            geometry_metadata={"source_prim_path": "/Root", "meters_per_unit": 1, "up_axis": "Z",
                               "bbox_min_m": [0, 0, 0], "bbox_max_m": size,
                               "source_to_canonical": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]},
            placement_metadata={"mount": mount},
            checks={"geometry": "PASSED", "dependencies": "PASSED", "annotation": "PASSED"},
        ))
    cosines = [[-.3, .3, -.3, -.3, -.3, -.3], [.29] * 6, [.9] * 6]
    images = [[[x, np.sqrt(1 - x*x)] for x in row] for row in cosines]
    return write_index(tmp_path, records, images, [[.6, .8], [.9, .1], [.1, .9]])


def test_six_view_max_and_sbert_rank_with_scores(index):
    catalog, metadata, folder = index
    retriever = MansionRetriever(catalog, folder, metadata=metadata, encoder=QueryEncoder())
    hits = retriever.search("mesh chair", AssetQuery(mount="FLOOR"))
    assert [h.record.asset_id for h in hits] == ["a", "b"]
    assert hits[0].score == pytest.approx(30.6)
    assert hits[0].clip_score == pytest.approx(30)
    assert hits[0].text_score == pytest.approx(.6)
    assert hits[0].best_view_id == "B"
    assert not hits[0].admitted


def test_threshold_applies_to_clip_before_combined_score(index):
    catalog, metadata, folder = index
    retriever = MansionRetriever(catalog, folder, metadata=metadata, threshold=29.5, encoder=QueryEncoder())
    retriever.arrays["text_features"][1] = [100, 1]
    assert [h.record.asset_id for h in retriever.search("chair", AssetQuery(mount="FLOOR"))] == ["a"]


def test_size_reranking_and_hard_constraints(index):
    catalog, metadata, folder = index
    retriever = MansionRetriever(catalog, folder, metadata=metadata, encoder=QueryEncoder())
    hits = retriever.search("chair", AssetQuery(mount="FLOOR", target_dimensions_m=(2, 1, 1)))
    assert [h.record.asset_id for h in hits] == ["b", "a"]
    assert hits[1].size_penalty == pytest.approx(10 / 3)
    assert hits[0].size_penalty == 0
    hits = retriever.search("chair", AssetQuery(mount="FLOOR", max_dimensions_m=(1.1, 1.1, 1.1)))
    assert [h.record.asset_id for h in hits] == ["a"]
    catalog.records["a"].checks["dependencies"] = "FAILED"
    assert retriever.search("chair", AssetQuery(mount="FLOOR", max_dimensions_m=(1.1, 1.1, 1.1))) == []


def test_stale_metadata_is_rejected(index):
    catalog, metadata, folder = index
    metadata.write_text(metadata.read_text() + "\n")
    with pytest.raises(ValueError, match="metadata"):
        MansionRetriever(catalog, folder, metadata=metadata, encoder=QueryEncoder())


def test_encoder_weights_must_match_index(index):
    catalog, metadata, folder = index
    encoder = QueryEncoder()
    encoder.metadata = {**MODELS, "clip_checkpoint_sha256": "other-weights"}
    retriever = MansionRetriever(catalog, folder, metadata=metadata, encoder=encoder)
    with pytest.raises(ValueError, match="encoder"):
        retriever.search("chair", AssetQuery())


def test_bad_query_embeddings_are_rejected(index):
    catalog, metadata, folder = index
    class BadEncoder(QueryEncoder):
        def encode_queries(self, texts):
            return np.array([[np.nan, 0]], dtype=np.float32), np.array([[1, 0]], dtype=np.float32)
    retriever = MansionRetriever(catalog, folder, metadata=metadata, encoder=BadEncoder())
    with pytest.raises(ValueError, match="query"):
        retriever.search("chair", AssetQuery())


def test_ranking_considers_all_candidates_before_limit(index, tmp_path):
    catalog, _, _ = index
    records = [catalog.records["a"].model_copy(update={"asset_id": f"asset_{i:03}"}) for i in range(270)]
    images = np.tile([.3, np.sqrt(.91)], (270, 6, 1))
    images[-1, :, :] = [.9, np.sqrt(.19)]
    catalog, metadata, folder = write_index(tmp_path, records, images, np.tile([1., 0.], (270, 1)))
    retriever = MansionRetriever(catalog, folder, metadata=metadata, encoder=QueryEncoder())
    assert retriever.search("chair", AssetQuery(limit=1))[0].record.asset_id == "asset_269"


def test_config_loads_index_lazily_and_resolves_relative_paths(index, tmp_path, monkeypatch):
    from legoscene.assets.config import load_asset_catalog
    from legoscene.assets import retrieval
    _, metadata, folder = index
    def forbidden(**kwargs):
        pytest.fail("Model weights must load only when a query is encoded")
    monkeypatch.setattr(retrieval, "FeatureEncoder", forbidden)
    path = tmp_path / "scene.json"
    path.write_text(json.dumps({"assets": {"metadata": metadata.name, "features": folder.name}}))
    assert load_asset_catalog(path).retriever is not None




def test_scores_match_reference_mansion(index):
    torch = pytest.importorskip("torch")
    root = Path(os.getenv("MANSION_REFERENCE_ROOT", str(Path(__file__).resolve().parents[2] / "MANSION")))
    path = root / "generation/objaverse_retriever.py"
    if not path.is_file():
        pytest.skip("MANSION reference checkout is not available")
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ObjathorRetriever")
    scope = {"torch": torch, "F": torch.nn.functional}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), scope)
    reference = scope["ObjathorRetriever"].__new__(scope["ObjathorRetriever"])
    catalog, metadata, folder = index
    retriever = MansionRetriever(catalog, folder, metadata=metadata, encoder=QueryEncoder())
    class Clip:
        def encode_text(self, texts):
            return torch.tensor([[1., 0.]])
    class Sbert:
        def encode(self, *args, **kwargs):
            return torch.tensor([[1., 0.]])
    reference.clip_model, reference.sbert_model = Clip(), Sbert()
    reference.clip_tokenizer = lambda texts: texts
    reference.clip_features = torch.from_numpy(retriever.arrays["image_features"])
    reference.sbert_features = torch.from_numpy(retriever.arrays["text_features"])
    reference.asset_ids = list(catalog.records)
    reference.use_text = True
    actual = retriever.search("chair", AssetQuery())
    expected = reference.retrieve(["chair"], threshold=28)
    assert [h.record.asset_id for h in actual] == [row[0] for row in expected]
    assert [h.score for h in actual] == pytest.approx([row[1] for row in expected], abs=1e-5)
