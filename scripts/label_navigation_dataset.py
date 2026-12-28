"""Add local trajectory corridors to a copy of a portable 3-D dataset with environment labels."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legoscene.navigation.spatial.navigation_backfill import backfill_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Original dataset directory")
    parser.add_argument("--output", required=True, help="New, separate dataset directory")
    args = parser.parse_args()
    print(json.dumps(backfill_dataset(args.dataset, args.output), indent=2, ensure_ascii=False))
