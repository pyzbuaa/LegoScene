"""Annotate measured ArtVIP assets using independent Isaac Sim material views."""

import argparse
import json

from openai import APIError

from legoscene.assets import AssetCatalog, AssetManifest
from legoscene.assets.annotation import annotate_record
from legoscene.assets.artvip import write_manifest
from legoscene.assets.usd import require_usd
from legoscene.llm import OpenAIWrapper
from legoscene.progress import message, step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata")
    parser.add_argument("--output", required=True)
    parser.add_argument("--root")
    parser.add_argument("--llm-config", default="config/llm.json", help="LLM JSON configuration (relative to project root)")
    parser.add_argument("--evidence-dir", default=".cache/resources/artvip-evidence")
    args = parser.parse_args()
    catalog = AssetCatalog.from_json(args.metadata, root=args.root)
    Tf, _, _, _ = require_usd()
    llm = OpenAIWrapper(args.llm_config)
    counts = {"total": len(catalog.records), "annotated": 0, "skipped": 0, "failed": 0}
    for index, record in enumerate(list(catalog.records.values()), 1):
        issues = [issue for issue in record.issues if not issue.startswith("asset_annotation_")]
        status = "NOT_CHECKED"
        if (record.geometry_metadata is None or record.checks.get("geometry") != "PASSED"
                or record.checks.get("dependencies") != "PASSED"):
            issues.append("asset_annotation_skipped:geometry_or_dependencies_not_ready")
            counts["skipped"] += 1
            message(f"跳过 {index}/{counts['total']} {record.asset_id}：几何测量或依赖检查未通过")
        else:
            try:
                with step(f"资产标注 {index}/{counts['total']} {record.asset_id}", heartbeat=True):
                    record = annotate_record(record, catalog.root, llm, args.evidence_dir)
                status = "PASSED"
                counts["annotated"] += 1
            except (APIError, OSError, ValueError, TypeError, KeyError, Tf.ErrorException) as exc:
                status = "FAILED"
                record = record.model_copy(update={"annotation_evidence": None})
                issues.append(f"asset_annotation_failed:{type(exc).__name__}:{exc}")
                counts["failed"] += 1
                message(f"标注失败，继续处理后续资产：{record.asset_id} | {exc}")
        catalog.records[record.asset_id] = record.model_copy(update={
            "checks": {**record.checks, "annotation": status}, "issues": issues,
        })
        write_manifest(
            AssetManifest(source_root=str(catalog.root), assets=list(catalog.records.values())),
            args.output,
        )
    if not catalog.records:
        write_manifest(AssetManifest(source_root=str(catalog.root), assets=[]), args.output)
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
