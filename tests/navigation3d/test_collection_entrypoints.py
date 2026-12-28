"""Exercise the public 3-D scripts with no installed robot assets or running simulator."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from legoscene.navigation.locomotion.paths import resolve_locomotion


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("entry", [
    "build_navigation3d",
    "sample_navigation3d",
    "render_navigation3d",
    "generate_navigation3d_instructions",
    "export_navigation3d_dataset",
])
def test_stage_help_works_outside_checkout(entry, tmp_path):
    result = subprocess.run(
        [sys.executable, ROOT / "scripts" / f"{entry}.py", "--help"],
        check=True, text=True, capture_output=True, cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": "", "CUDA_VISIBLE_DEVICES": ""},
    )
    assert "LegoScene 3-D navigation" in result.stdout


def test_profile_references_preserve_venv_and_uri(tmp_path):
    python = tmp_path / "python"
    python.symlink_to(sys.executable)
    profile = {"python": "python", "policy": "../go2.jit", "robot_usd": "omniverse://local/go2.usd"}
    paths = resolve_locomotion(profile, tmp_path / "profile.json")
    assert paths["python"] == str(python)
    assert paths["policy"] == str(tmp_path.parent / "go2.jit")
    assert paths["robot_usd"] == profile["robot_usd"]
    assert profile["python"] == "python"


def test_plan_four_tasks_from_scratch(tmp_path):
    source, out = tmp_path / "in", tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": "", "LEGOSCENE_CPU_PYTHON": sys.executable, "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, ROOT / "scripts/make_navigation3d_demo.py", source],
                   env=env, cwd=tmp_path, check=True)
    subprocess.run(["bash", ROOT / "scripts/collect_navigation3d.sh", "--batch", source / "batch.json",
                    "--output", out, "--plan-only"], env=env, cwd=tmp_path, check=True)
    report = json.loads((out / "progress.json").read_text())
    assert report["phase"] == "preview" and not report["failed_scenes"]
    assert report["successes"] == 0
    tasks = set()
    for group in report["groups"]:
        assert not group["rollouts"]
        path = Path(group["rounds"][0]["tasks"]) / "episodes.jsonl"
        for line in path.read_text().splitlines():
            row = json.loads(line)
            assert not row["robot_traversal_verified"]
            assert row["environment_corridor"]["cells"]
            tasks.add(row["task"])
    assert tasks == {"flat", "under_table", "upstairs", "downstairs"}
