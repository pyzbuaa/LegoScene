"""Extract local CLIP/SBERT features from annotated ArtVIP assets and six RGB views."""

import argparse
import json

from legoscene.assets.features import extract_features, load_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", help="Prepared asset metadata JSON")
    parser.add_argument("--output-dir", default=".cache/resources")
    parser.add_argument("--root", help="Override the USD source root")
    parser.add_argument("--evidence-dir", default=".cache/resources/artvip-evidence")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--offline", action="store_true", help="Use cached model weights without Hub requests")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    result = extract_features(
        args.metadata, args.output_dir, evidence_dir=args.evidence_dir, root=args.root,
        device=args.device, batch_size=args.batch_size, offline=args.offline,
    )
    load_features(args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
