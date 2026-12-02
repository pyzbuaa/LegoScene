import sys
from types import SimpleNamespace

import pytest

from legoscene.scene import pipeline as scene_pipeline
from scripts import run


@pytest.mark.parametrize("llm_config", [None, "config/llm.qwen-8b.json"])
@pytest.mark.parametrize("resume", [False, True])
def test_run_cli_passes_selected_model_config(tmp_path, monkeypatch, llm_config, resume):
    arguments = ["run.py"]
    if llm_config is not None:
        arguments += ["--llm-config", llm_config]
    if resume:
        scene_config = tmp_path / "scene.json"
        scene_config.write_text("{}")
        arguments += ["--scene-config", str(scene_config), "--resume", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", arguments)
    calls = []

    def generate(config, **kwargs):
        calls.append(("generate", config))
        return SimpleNamespace(portable={})

    def restore(config, run_dir, **kwargs):
        calls.append(("resume", config))
        assert run_dir == str(tmp_path)
        return SimpleNamespace(portable={})

    monkeypatch.setattr(run, "run_pipeline", generate)
    monkeypatch.setattr(scene_pipeline, "resume_scene", restore)
    run.main()
    assert len(calls) == 1
    mode, config = calls[0]
    assert mode == ("resume" if resume else "generate")
    assert config.llm_config_path == (llm_config or "config/llm.json")
