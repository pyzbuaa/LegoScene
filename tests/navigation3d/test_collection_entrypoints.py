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
            if row["task"] == "under_table":
                from legoscene.navigation.spatial.physics import collect
                assert row["planning_only"] and row["route"]["planning_only"]
                assert "forward_speed_m_s" not in row
                with pytest.raises(ValueError, match="standing Go2 policy"):
                    collect(path.parent, tmp_path / "not_collected")
                assert not (tmp_path / "not_collected").exists()
            else:
                from legoscene.navigation.locomotion.run import validate_route
                validate_route(row["route"])
                assert not row.get("planning_only")
            tasks.add(row["task"])
    assert tasks == {"flat", "under_table", "upstairs", "downstairs"}
    # The standard collection suite must never include a geometry-only directory.
    suite = tmp_path / "suite"
    subprocess.run([sys.executable, ROOT / "scripts/sample_navigation3d.py",
                    "--navigation", out / "scenes/two_levels/map_001",
                    "--per-task", "1", "--output", suite], env=env, cwd=tmp_path, check=True)
    report = json.loads((suite / "suite.json").read_text())
    assert report["complete"]
    assert set(report["tasks"]) == {"flat", "upstairs", "downstairs"}


def test_default_quotas_and_controller_only_support_standing():
    from legoscene.navigation.locomotion.run import validate_route

    for kind in ("actions", "collection"):
        template = ROOT / "config" / f"navigation.{kind}.example.json"
        assert set(json.loads(template.read_text())["actions"]) == {"flat", "upstairs", "downstairs"}
    help_text = subprocess.run(
        [sys.executable, "-m", "legoscene.navigation.locomotion.run", "--help"],
        capture_output=True, text=True, check=True, cwd=ROOT,
    ).stdout
    assert "--wtw-profile" not in help_text
    for field in ({"planning_only": True}, {"overhead_passage": {}}, {"posture_schedule": {}}):
        with pytest.raises(ValueError, match="standing routes only"):
            validate_route(field)


def test_physical_collection_rejects_table_before_accessing_gpu(tmp_path):
    from legoscene.navigation.spatial import collection

    with pytest.raises(ValueError, match="plan-only"):
        collection.run({"actions": {"under_table": 1}}, tmp_path, tmp_path / "out",
                       gpus=[0], plan_only=False, resume=False)
    assert not (tmp_path / "out").exists()
