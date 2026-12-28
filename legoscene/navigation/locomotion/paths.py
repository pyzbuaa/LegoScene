"""Resolve paths to simulator assets without downloading models or starting Isaac."""
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
NAVILA_ROOT = Path(os.environ.get("LEGOSCENE_NAVILA_ROOT", PROJECT_ROOT)).expanduser().resolve()
ISAACLAB_ROOT = Path(os.environ.get("ISAACLAB_ROOT", PROJECT_ROOT / "external" / "IsaacLab")).expanduser()


def resolve_locomotion(profile, config_path):
    """Anchor file paths to their declaring JSON, preserving venv symlinks and USD URIs."""
    base = Path(config_path).resolve().parent
    result = dict(profile)
    for key in ("python", "isaaclab_root", "bench_root", "policy", "robot_usd", "wtw_profile"):
        value = profile.get(key)
        if not value or (key == "robot_usd" and "://" in value):
            continue
        result[key] = os.path.abspath(base / Path(value).expanduser())
    return result
