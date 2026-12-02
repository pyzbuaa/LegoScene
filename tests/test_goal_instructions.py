"""VLNTube-style target captions, template fusion and three-style augmentation."""

import json
import ast
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from legoscene.assets.artvip import file_hash
from legoscene.navigation.goal_instructions import generate_goal_instructions, goal_templates, validate_styles
from legoscene.navigation import instruction_prompts
from test_navigation_instructions import instruction_inputs
from test_navigation_observations import episode, observation_tasks
from test_navigation_sampling import usd_inputs


@pytest.fixture
def relational_inputs(instruction_inputs):
    inputs, _, _ = instruction_inputs
    for item in inputs["episodes"]:
        item["episode"].update(goal_id="goal_shared", relational_goal={
            "target_id": item["episode"]["target_prim_path"], "reference_id": "/World/Chair",
            "reference_category": "chair", "relation": "near", "reverse_relation": "near"})
        item["target"]["room_id"] = "main"
        image = item["images"][-1]
        pixels = np.zeros((224, 224, 3), dtype=np.uint8)
        pixels[:, 112:] = 200
        Image.fromarray(pixels).save(image)
        inputs["input_sha256"][str(image)] = file_hash(image)
    return inputs


class GoalKimi:
    model_name = "kimi-test"
    thinking = "disabled"
    temperature = .3
    max_tokens = 16384
    _client_kwargs = {"base_url": "https://configured.example/v1", "api_key": "do-not-leak"}

    def __init__(self, invalid_fusion=False):
        self.calls = []
        self.invalid_fusion = invalid_fusion

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if kwargs.get("json_mode"):
            if self.invalid_fusion:
                return '{"formal":"Incomplete"}'
            return json.dumps({"formal": "Approach the desk beside the chair and stop nearby.",
                               "natural": "Head to the desk by the chair and stop next to it.",
                               "casual": "Find the desk by the chair. Stop there."})
        return "A light wood desk stands near a chair."


def test_goal_templates_are_navigation_only(relational_inputs):
    templates = goal_templates(relational_inputs["episodes"][0])
    assert len(templates) == 10
    assert all("stop near" in text.lower() for text in templates)
    assert all("desk" in text and "chair" in text for text in templates)
    assert not any("sit on" in text or "interact with" in text for text in templates)


def test_shared_goals_caption_and_fuse_once_and_resume(relational_inputs, tmp_path):
    llm = GoalKimi()
    report = generate_goal_instructions(relational_inputs, llm, tmp_path / "instructions")
    assert report["counts"]["generated"] == 1
    assert len(llm.calls) == 2
    assert not llm.calls[0][1]["json_mode"] and llm.calls[1][1]["json_mode"]
    result = json.loads((tmp_path / "instructions/goal_inst_aug_enhance.json").read_text())["goal_shared"]
    assert set(result["augmented_instructions"]) == {"formal", "natural", "casual"}
    assert len(result["instruction"]) == 10 and len(result["episode_ids"]) == 2
    generate_goal_instructions(relational_inputs, llm, tmp_path / "instructions")
    assert len(llm.calls) == 2
    assert "do-not-leak" not in (tmp_path / "instructions/goal_enhancement/run.json").read_text()


def test_cached_goal_target_association_is_checked(relational_inputs, tmp_path):
    llm = GoalKimi()
    output = tmp_path / "instructions"
    generate_goal_instructions(relational_inputs, llm, output)
    path = output / "goal_enhancement/goals/goal_shared/instruction.json"
    record = json.loads(path.read_text())
    record["target_prim_path"] = "/World/Wrong"
    path.write_text(json.dumps(record))
    generate_goal_instructions(relational_inputs, llm, output)
    assert len(llm.calls) == 3
    assert json.loads(path.read_text())["target_prim_path"] != "/World/Wrong"


@pytest.mark.parametrize("value", [{"formal": "x"}, {"formal": "x", "natural": "", "casual": "x"}])
def test_all_three_nonempty_styles_are_required(value):
    with pytest.raises(ValueError):
        validate_styles(json.dumps(value))


def test_failed_fusion_resumes_without_repeating_caption(relational_inputs, tmp_path):
    llm = GoalKimi(invalid_fusion=True)
    output = tmp_path / "instructions"
    assert generate_goal_instructions(relational_inputs, llm, output)["counts"]["failed"] == 1
    assert len(llm.calls) == 3
    llm.invalid_fusion = False
    assert generate_goal_instructions(relational_inputs, llm, output)["counts"]["generated"] == 1
    assert len(llm.calls) == 4 and llm.calls[-1][1]["json_mode"]
    assert not (output / "goal_enhancement/goals/goal_shared/failure.json").exists()


def test_unclear_image_uses_templates_without_caption_call(instruction_inputs, tmp_path):
    inputs = instruction_inputs[0]
    item = inputs["episodes"][0]
    item["episode"].update(goal_id="goal_test", relational_goal={"reference_category": "chair",
                          "reference_id": "/World/Chair", "relation": "near"})
    item["target"]["room_id"] = "main"
    llm = GoalKimi()
    report = generate_goal_instructions(inputs, llm, tmp_path / "instructions")
    assert report["counts"] == {"generated": 1, "failed": 0, "pending": 0, "skipped": 1}
    assert len(llm.calls) == 1 and llm.calls[0][1]["json_mode"]
    assert "Image is problematic" in llm.calls[0][0][0]["content"]


def test_goal_selection_leaves_other_goals_pending(relational_inputs, tmp_path):
    relational_inputs["episodes"][1]["episode"]["goal_id"] = "goal_other"
    selected = relational_inputs["episodes"][0]["episode"]["episode_id"]
    llm = GoalKimi()
    output = tmp_path / "instructions"
    report = generate_goal_instructions(relational_inputs, llm, output, language="zh", episode_ids=[selected])
    assert report["counts"]["generated"] == 1 and report["counts"]["pending"] == 1
    assert "in Chinese" in llm.calls[1][0][0]["content"]
    report = generate_goal_instructions(relational_inputs, llm, output, language="zh")
    assert report["counts"]["generated"] == 2 and len(llm.calls) == 4


def test_unsafe_goal_id_is_rejected(relational_inputs, tmp_path):
    relational_inputs["episodes"][0]["episode"]["goal_id"] = "../../escaped"
    with pytest.raises(ValueError, match="goal ID"):
        generate_goal_instructions(relational_inputs, GoalKimi(), tmp_path / "instructions")
    assert not (tmp_path / "escaped").exists()


def test_original_vlntube_prompts_and_templates_are_preserved():
    root = Path(__file__).resolve().parents[2] / "VLNTube"
    for relative, names in [("instube/prompt.py", ["VLN_PROMPT_IMAGE_SEQUENCE", "CAPTION_GENERATION_PROMPT", "REWRITE_PROMPT_FUSION"]),
                            ("vistube/goal_gen/template.py", ["smart_templates_v4"])]:
        path = root / relative
        if not path.exists():
            pytest.skip("VLNTube reference checkout is unavailable")
        assignments = {target.id: ast.literal_eval(node.value) for node in ast.parse(path.read_text()).body
                       if isinstance(node, ast.Assign) for target in node.targets
                       if isinstance(target, ast.Name) and target.id in names}
        assert set(assignments) == set(names)
        for name, value in assignments.items():
            assert getattr(instruction_prompts, name) == value
