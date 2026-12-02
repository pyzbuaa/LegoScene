"""Register local ArtVIP entries into a portable JSON catalog."""

import argparse
import json
from collections import Counter

from legoscene.assets.artvip import register_artvip, write_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", help="Original ArtVIP directory")
    parser.add_argument("--output", default=".cache/resources/artvip.json", help="Output metadata JSON")
    parser.add_argument("--measure", action="store_true", help="Measure USD geometry (requires the assets extra)")
    parser.add_argument("--limit", type=int, help="Register only the first N entries, retaining root-relative IDs")
    args = parser.parse_args()
    manifest = register_artvip(args.root, measure=args.measure, limit=args.limit)
    output = write_manifest(manifest, args.output)
    print(json.dumps({
        "metadata": str(output),
        "registered": len(manifest.assets),
        "measured": sum(record.dimension_source == "MEASURED" for record in manifest.assets),
        "categories": dict(sorted(Counter(record.category for record in manifest.assets).items())),
        "status": "discovery_only_unprepared",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
