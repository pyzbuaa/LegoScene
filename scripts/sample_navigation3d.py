"""Sample LegoScene routes and certify their 3-D corridors."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legoscene.navigation.spatial.cli import main


if __name__ == "__main__":
    main("sample")
