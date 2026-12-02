"""Offline CLIP image and SBERT text features for the measured ArtVIP catalog."""

import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from .artvip import file_hash
from .catalog import AssetCatalog
from .views import VIEW_OFFSETS, load_render_views
from ..progress import message, step

CLIP_MODEL = "ViT-L-14"
CLIP_PRETRAINED = "laion2b_s32b_b82k"
SBERT_MODEL = "sentence-transformers/all-mpnet-base-v2"
FEATURE_SCHEMA = "legoscene.asset_features.v1"


class FeatureEncoder:
    def __init__(self, *, device="auto", offline=False):
        import open_clip
        import torch
        from huggingface_hub import hf_hub_download, snapshot_download
        from sentence_transformers import SentenceTransformer

        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if self.device == "auto":
            self.device = "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but no usable GPU is available")
        config = open_clip.get_pretrained_cfg(CLIP_MODEL, CLIP_PRETRAINED)
        checkpoint = hf_hub_download(
            repo_id=config["hf_hub"].rstrip("/"), filename="open_clip_pytorch_model.bin",
            local_files_only=offline,
        )
        sbert_path = snapshot_download(
            repo_id=SBERT_MODEL, local_files_only=offline,
            allow_patterns=["*.json", "*.txt", "model.safetensors", "1_Pooling/*", "2_Normalize/*"],
        )
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL, pretrained=checkpoint, device=self.device,
            image_mean=config["mean"], image_std=config["std"],
            image_interpolation=config["interpolation"], image_resize_mode=config["resize_mode"],
        )
        self.clip_model.eval()
        self.clip_tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
        self.sbert_model = SentenceTransformer(sbert_path, device=self.device, local_files_only=offline)
        self.metadata = {
            "clip_model": CLIP_MODEL, "clip_pretrained": CLIP_PRETRAINED,
            "clip_revision": Path(checkpoint).parent.name,
            "clip_checkpoint_sha256": file_hash(Path(checkpoint)),
            "clip_preprocess": self.clip_model.visual.preprocess_cfg,
            "clip_normalized": True,
            "sbert_model": SBERT_MODEL, "sbert_revision": Path(sbert_path).name,
            "sbert_weights_sha256": file_hash(Path(sbert_path) / "model.safetensors"),
            "sbert_normalize_embeddings": False,
            "device": self.device,
            "versions": {name: importlib.metadata.version(name) for name in
                         ("torch", "torchvision", "open-clip-torch", "sentence-transformers", "transformers")},
        }

    def encode_images(self, paths, batch_size):
        import torch
        import torch.nn.functional as F
        from PIL import Image

        rows = []
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(self.preprocess(image.convert("RGB")))
            with torch.inference_mode():
                batch = torch.stack(images).to(self.device)
                features = self.clip_model.encode_image(batch).float()
                rows.append(F.normalize(features, dim=-1).cpu().numpy())
            message(f"CLIP 图片编码 {min(start + batch_size, len(paths))}/{len(paths)}")
        return np.concatenate(rows)

    def encode_texts(self, texts, batch_size):
        return self.sbert_model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                       normalize_embeddings=False, show_progress_bar=True).astype(np.float32)

    def encode_queries(self, texts):
        import torch
        import torch.nn.functional as F

        with torch.inference_mode():
            tokens = self.clip_tokenizer(texts).to(self.device)
            clip = F.normalize(self.clip_model.encode_text(tokens).float(), dim=-1).cpu().numpy()
        sbert = self.sbert_model.encode(texts, convert_to_numpy=True,
                                        normalize_embeddings=False, show_progress_bar=False)
        return clip, np.asarray(sbert, dtype=np.float32)


def _validate_arrays(arrays, count):
    images, texts = arrays["image_features"], arrays["text_features"]
    if (count < 1 or images.ndim != 3 or images.shape[:2] != (count, 6) or images.shape[2] == 0
            or texts.ndim != 2 or texts.shape[0] != count or texts.shape[1] == 0):
        raise ValueError("Feature shapes do not match asset IDs and six views")
    if images.dtype != np.float32 or texts.dtype != np.float32:
        raise ValueError("Feature arrays must use float32")
    if not np.isfinite(images).all() or not np.isfinite(texts).all():
        raise ValueError("Features contain non-finite values")
    if not np.allclose(np.linalg.norm(images, axis=-1), 1, atol=1e-4):
        raise ValueError("CLIP features must be nonzero unit vectors")
    if np.any(np.linalg.norm(texts, axis=-1) < 1e-10):
        raise ValueError("SBERT features contain zero vectors")


def extract_features(metadata, output_dir, *, evidence_dir=".cache/resources/artvip-evidence",
                     root=None, device="auto", batch_size=32, offline=False, encoder=None):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    metadata = Path(metadata).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    archive = output_dir / "artvip.features.npz"
    manifest_path = output_dir / "artvip.features.json"
    if metadata in {archive, manifest_path}:
        raise ValueError("Feature output cannot overwrite its input metadata")
    input_hash = file_hash(metadata)
    catalog = AssetCatalog.from_json(metadata, root=root)
    entries, image_paths, texts, skipped = [], [], [], []
    with step("校验资产及六视角图片", heartbeat=True):
        for index, record in enumerate(sorted(catalog.records.values(), key=lambda r: r.asset_id), 1):
            if (record.admission_status == "REJECTED" or record.checks.get("geometry") != "PASSED"
                    or record.checks.get("dependencies") != "PASSED"):
                skipped.append({"asset_id": record.asset_id, "reason": "geometry_dependencies_or_admission_not_ready"})
                continue
            if record.checks.get("annotation") != "PASSED" or not record.description.strip():
                skipped.append({"asset_id": record.asset_id, "reason": "annotation_or_description_not_ready"})
                continue
            paths, receipt = load_render_views(record, catalog.root, evidence_dir)
            text = f"{record.category}. {' '.join(record.description.split())}"
            entries.append({
                "asset_id": record.asset_id, "content_hash": record.content_hash,
                "annotation_evidence": record.annotation_evidence,
                "text": text, "text_sha256": "sha256:" + hashlib.sha256(text.encode()).hexdigest(),
                "images": [{"id": view_id, "path": str(path.resolve()), "sha256": item["sha256"]}
                           for view_id, path, item in zip(VIEW_OFFSETS, paths, receipt["views"])],
            })
            image_paths.extend(paths)
            texts.append(text)
            if index % 50 == 0 or index == len(catalog.records):
                message(f"已校验 {index}/{len(catalog.records)}，可编码 {len(entries)}")
    if not entries:
        raise ValueError("No annotated assets with valid six-view material previews")
    with step("加载 CLIP 与 SBERT", heartbeat=True):
        encoder = encoder or FeatureEncoder(device=device, offline=offline)
    with step("编码资产图片与文本", heartbeat=True):
        images = np.asarray(encoder.encode_images(image_paths, batch_size), dtype=np.float32)
        texts_encoded = np.asarray(encoder.encode_texts(texts, batch_size), dtype=np.float32)
    if images.ndim != 2 or images.shape[0] != len(entries) * 6:
        raise ValueError("Image encoder returned an unexpected row count")
    arrays = {
        "asset_ids": np.asarray([entry["asset_id"] for entry in entries], dtype=np.str_),
        "image_features": images.reshape(len(entries), 6, -1),
        "text_features": texts_encoded,
    }
    _validate_arrays(arrays, len(entries))
    for entry in entries:
        for image in entry["images"]:
            if file_hash(Path(image["path"])) != image["sha256"]:
                raise ValueError("Render images changed during feature encoding")
    if file_hash(metadata) != input_hash:
        raise ValueError("Input metadata changed during feature encoding")
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(archive)
    info = {
        "schema_version": FEATURE_SCHEMA, "source_metadata": str(metadata),
        "source_metadata_sha256": input_hash, "source_root": str(catalog.root),
        "text_template": "{category}. {description_with_whitespace_collapsed}",
        "models": encoder.metadata, "view_order": list(VIEW_OFFSETS),
        "total": len(catalog.records), "indexed": len(entries), "skipped": skipped,
        "image_shape": list(arrays["image_features"].shape),
        "text_shape": list(arrays["text_features"].shape),
        "features_file": archive.name, "features_sha256": file_hash(archive), "assets": entries,
    }
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    return {"archive": str(archive), "manifest": str(manifest_path), "indexed": len(entries),
            "skipped": len(skipped), "image_shape": info["image_shape"], "text_shape": info["text_shape"]}


def load_features(output_dir):
    output_dir = Path(output_dir).expanduser().resolve()
    info = json.loads((output_dir / "artvip.features.json").read_text(encoding="utf-8"))
    if info.get("schema_version") != FEATURE_SCHEMA or info.get("features_file") != "artvip.features.npz":
        raise ValueError("Invalid feature manifest")
    archive = output_dir / info["features_file"]
    if file_hash(archive) != info["features_sha256"]:
        raise ValueError("Feature archive checksum mismatch")
    with np.load(archive, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in ("asset_ids", "image_features", "text_features")}
    ids = arrays["asset_ids"].tolist()
    if (ids != [entry["asset_id"] for entry in info["assets"]] or len(set(ids)) != len(ids)
            or len(ids) != info["indexed"] or info.get("view_order") != list(VIEW_OFFSETS)):
        raise ValueError("Feature rows do not match unique asset IDs and ordered views")
    _validate_arrays(arrays, len(ids))
    if (list(arrays["image_features"].shape) != info["image_shape"]
            or list(arrays["text_features"].shape) != info["text_shape"]):
        raise ValueError("Feature dimensions do not match the manifest")
    return arrays, info
