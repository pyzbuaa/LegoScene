"""MANSION retrieval over upstream Objaverse-THOR CLIP/SBERT pickle features."""

import hashlib
import json
import math
import pickle
from pathlib import Path

import numpy as np

from .artvip import file_hash
from .features import CLIP_MODEL, CLIP_PRETRAINED, SBERT_MODEL, FeatureEncoder
from .models import normalize_label
from .objaverse import annotation_size
from .retrieval import SemanticResult
from ..progress import step


MOUNT_FLAGS = {"FLOOR": "onFloor", "WALL": "onWall", "CEILING": "onCeiling", "SURFACE": "onObject"}


class ObjaverseThorRetriever:
    def __init__(self, catalog, feature_dir, *, threshold=28, device="auto", encoder=None):
        folder = Path(feature_dir).expanduser().resolve()
        paths = [folder / name for name in ("clip_features.pkl", "sbert_features.pkl")]
        data = []
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Missing MANSION upstream feature file: {path}")
            # Upstream features are trusted local pickle files, as in MANSION.
            with path.open("rb") as stream:
                data.append(pickle.load(stream))
        clip, sbert = data
        uids = clip["uids"]
        if uids != sbert["uids"] or len(set(uids)) != len(uids) or not uids:
            raise ValueError("CLIP/SBERT feature UIDs must be aligned, unique and nonempty")
        images = np.asarray(clip["img_features"], dtype=np.float32)
        texts = np.asarray(sbert["text_features"], dtype=np.float32)
        if (images.ndim != 3 or images.shape[0] != len(uids) or min(images.shape[1:]) < 1
                or texts.ndim != 2 or texts.shape[0] != len(uids) or texts.shape[1] < 1):
            raise ValueError("Invalid upstream feature shapes")
        if not np.isfinite(images).all() or not np.isfinite(texts).all():
            raise ValueError("Upstream features contain nonfinite values")
        norms = np.linalg.norm(images, axis=-1, keepdims=True)
        if np.any(norms < 1e-10) or np.any(np.linalg.norm(texts, axis=-1) < 1e-10):
            raise ValueError("Upstream features contain zero vectors")
        self.raw_image_features = images
        self._image_features = None
        self.text_features = texts  # MANSION uses the raw SBERT dot product.
        self.asset_ids = uids
        if not math.isfinite(threshold) or not 0 <= threshold <= 100:
            raise ValueError("CLIP threshold must be finite and between 0 and 100")
        self.catalog, self.threshold, self.device, self.encoder = catalog, threshold, device, encoder
        hashes = {path.name: file_hash(path) for path in paths}
        self.info = {
            "features_sha256": "sha256:" + hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
            "feature_files": hashes, "source_metadata_sha256": file_hash(catalog.metadata),
            "view_order": [f"upstream_{i}" for i in range(images.shape[1])],
            "models": {"clip_model": CLIP_MODEL, "clip_pretrained": CLIP_PRETRAINED, "sbert_model": SBERT_MODEL},
            "model_provenance": "MANSION configuration; upstream pickles do not embed model revisions or weight hashes",
            "indexed": len(uids), "locally_available": sum(uid in catalog.annotations for uid in uids),
            "unindexed_annotations": len(set(catalog.annotations) - set(uids)),
            "size_source": "upstream_annotation_bbox",
        }

    @property
    def image_features(self):
        if self._image_features is None:
            images = self.raw_image_features
            self._image_features = images / np.linalg.norm(images, axis=-1, keepdims=True)
        return self._image_features

    def rank(self, text, query, *, threshold=None):
        """Rank the full index before limiting conversion; never requires USD."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("A nonempty retrieval query is required")
        if self.encoder is None:
            with step("加载 CLIP/SBERT 检索模型", heartbeat=True):
                self.encoder = FeatureEncoder(device=self.device, offline=True)
        if any(self.encoder.metadata.get(key) != value for key, value in self.info["models"].items()):
            raise ValueError("Query encoder must use MANSION's CLIP/SBERT models")
        clip, sbert = (np.asarray(value) for value in self.encoder.encode_queries([text]))
        if (clip.shape != (1, self.image_features.shape[-1]) or sbert.shape != (1, self.text_features.shape[-1])
                or not np.isfinite(clip).all() or not np.isfinite(sbert).all()
                or not np.allclose(np.linalg.norm(clip, axis=-1), 1, atol=1e-4)
                or np.linalg.norm(sbert) < 1e-10):
            raise ValueError("Invalid query embedding shapes, values or CLIP normalization")
        view_scores = 100 * np.einsum("qd,nvd->qnv", clip, self.image_features)[0]
        clip_scores = view_scores.max(axis=-1)
        text_scores = (sbert @ self.text_features.T)[0]
        category = normalize_label(query.category) if query.category else None
        results = []
        for row in np.flatnonzero(clip_scores > (self.threshold if threshold is None else threshold)):
            uid = self.asset_ids[row]
            annotation = self.catalog.annotations.get(uid)
            if annotation is None or uid in self.catalog.failures or (query.asset_id and query.asset_id != uid):
                continue
            if category and normalize_label(annotation.get("category") or "unknown") != category:
                continue
            if query.mount in MOUNT_FLAGS and annotation.get(MOUNT_FLAGS[query.mount]) is not True:
                continue
            if query.mount == "FREE" and any(annotation.get(flag) for flag in MOUNT_FLAGS.values()):
                continue
            if query.mount == "FLOOR" and (annotation.get("onCeiling") or any(
                    word in (annotation.get("category") or "").lower() for word in ("door", "window", "frame"))):
                continue
            size = annotation_size(annotation)
            if size is None and (query.max_dimensions_m or query.target_dimensions_m):
                continue
            if size and query.max_dimensions_m:
                orientations = [size, (size[1], size[0], size[2])] if query.allow_rotation else [size]
                if not any(all(a <= b for a, b in zip(s, query.max_dimensions_m)) for s in orientations):
                    continue
            penalty = 10 * float(np.mean(np.abs(np.sort(size) - np.sort(query.target_dimensions_m)))) if (
                query.target_dimensions_m is not None) else 0.0
            results.append({
                "asset_id": uid, "score": float(clip_scores[row] + text_scores[row]) - penalty,
                "clip_score": float(clip_scores[row]), "text_score": float(text_scores[row]),
                "size_penalty": penalty, "best_view_id": self.info["view_order"][int(view_scores[row].argmax())],
            })
        return sorted(results, key=lambda item: (-item["score"], item["asset_id"]))

    def search(self, text, query, *, threshold=None):
        if self.catalog.run_root is None:
            raise ValueError("Bind Objaverse-THOR to a scene with prepare_run(run_dir) first")
        ranked = self.rank(text, query, threshold=threshold)
        scores = {item["asset_id"]: item for item in ranked}
        results = []
        for hit in self.catalog.prepare_candidates([item["asset_id"] for item in ranked], query):
            values = {key: value for key, value in scores[hit.record.asset_id].items() if key != "asset_id"}
            results.append(SemanticResult(record=hit.record, dimensional_status=hit.dimensional_status, **values))
        return results
