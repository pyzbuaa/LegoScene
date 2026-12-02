import json

import numpy as np
import pytest
from PIL import Image

from legoscene.navigation.instructions import (
    generate_instructions, load_instruction_inputs, request_messages, request_prompt, route_segments,
    crosses_room_boundary, room_sequence, select_frames, validate_response,
)
from legoscene.navigation.observations import load_observation_inputs
from legoscene.scene.common import save_json
from test_navigation_observations import episode, observation_tasks
from test_navigation_sampling import usd_inputs


@pytest.fixture
def instruction_inputs(observation_tasks):
    tasks, config = observation_tasks
    episodes_path = tasks / "episodes.jsonl"
    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines()]
    target = "/World/Floor_1/Objects/main_desk_0"
    for item in episodes:
        item.update(target_instance_id=target, target_prim_path=target)
    episodes_path.write_text("\n".join(json.dumps(item) for item in episodes) + "\n")
    save_json(tasks / "targets.json", [{"instance_id": target, "prim_path": target, "category": "desk", "object_name": "desk"}])
    inputs = load_observation_inputs(tasks, config)
    base = tasks.parent / "observations"
    summaries = []
    for item in episodes:
        folder = base / "episodes" / item["episode_id"]
        (folder / "rgb").mkdir(parents=True)
        frames = []
        for index, state in enumerate(item["reference_states"]):
            rgb = f"rgb/{index:06d}.png"
            Image.new("RGB", config.camera.resolution, (index * 30, 80, 60)).save(folder / rgb)
            frames.append({"state_index": index, "body_state": state, "rgb": rgb,
                           "action_to_next": item["actions"][index] if index < len(item["actions"]) else None})
        (folder / "frames.jsonl").write_text("\n".join(json.dumps(frame) for frame in frames) + "\n")
        mask = np.zeros((224, 224), dtype=np.uint8)
        mask[:8, :8] = 255
        Image.fromarray(mask).save(folder / "goal_mask.png")
        summaries.append({"episode_id": item["episode_id"], "frame_count": len(frames),
                          "frames": str((folder / "frames.jsonl").relative_to(base)),
                          "goal_mask": str((folder / "goal_mask.png").relative_to(base)),
                          "goal_visibility": {"checked": True, "target_visible": True, "visible_pixels": 64,
                                              "target_prim_path": target}})
    save_json(base / "metadata.json", {"schema_version": "legoscene.navigation_observations.v1", "status": "complete",
              "config": config.model_dump(), "config_sha256": config.identity(),
              "input_sha256": inputs["input_sha256"], "episodes": summaries})
    return load_instruction_inputs(base, tasks, 30), base, tasks


def test_route_response_is_complete_natural_language(instruction_inputs):
    item = instruction_inputs[0]["episodes"][0]
    text = "Turn left, walk toward the desk, and stop beside it."
    assert validate_response(text, item, "en") == text


@pytest.mark.parametrize("raw", ["", "   ", "{}", "[]", "```text\nTurn left\n```", "Go to /World/Target."])
def test_route_response_rejects_empty_annotations_and_internal_identifiers(instruction_inputs, raw):
    with pytest.raises(ValueError):
        validate_response(raw, instruction_inputs[0]["episodes"][0], "en")


def test_prompt_keeps_motion_facts_without_forcing_annotation_output(instruction_inputs):
    item = instruction_inputs[0]["episodes"][0]
    prompt = request_prompt(item, "en")
    facts = json.loads(prompt.split("Route facts:\n")[1])
    assert facts["segments"][0]["turn_deg"] == 15
    assert "Return only one complete natural-language navigation instruction" in prompt
    assert not any("required_turn_command" in segment or "allowed_evidence_frame_indices" in segment
                   for segment in facts["segments"])


class FakeKimi:
    model_name = "kimi-test"
    thinking = "disabled"
    temperature = .3
    max_tokens = 16384
    _client_kwargs = {"base_url": "https://configured.example/v1", "api_key": "do-not-leak"}

    def __init__(self, *, fail_first=False, failing_ids=()):
        self.calls = []
        self.fail_first = fail_first
        self.failing_ids = set(failing_ids)

    def chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        facts = json.loads(messages[0]["content"][0]["text"].split("Route facts:\n")[1])
        if facts["episode_id"] in self.failing_ids:
            raise ValueError("simulated provider failure")
        if self.fail_first and len(self.calls) == 1:
            return '{"wrong":"schema"}'
        return "Turn left, walk toward the desk, and stop beside it."


def test_segments_preserve_motion_turn_sign_and_stop(instruction_inputs):
    inputs, _, _ = instruction_inputs
    segments = inputs["episodes"][0]["segments"]
    assert [segment["action"] for segment in segments] == ["turn_left", "forward", "stop"]
    assert segments[0]["turn_deg"] == pytest.approx(15)
    assert segments[1]["distance_m"] == .25
    assert segments[-1]["start_state_index"] == 2 and segments[-1]["end_state_index"] == 3


def test_frame_sampling_is_bounded_ordered_and_keeps_turn_boundaries():
    segments = [{"action": "turn_right", "turn_deg": -90, "start_state_index": 0, "end_state_index": 6}]
    indices = select_frames(49, segments, 30)
    assert len(indices) == len(set(indices)) == 30
    assert indices == sorted(indices)
    assert {0, 6, 48} <= set(indices)
    assert indices == select_frames(49, segments, 30)
    assert select_frames(4, [], 30) == [0, 1, 2, 3]
    for limit in (1, 31):
        with pytest.raises(ValueError):
            select_frames(49, segments, limit)


def test_multimodal_request_has_labeled_frames_and_goal_mask(instruction_inputs):
    item = instruction_inputs[0]["episodes"][0]
    messages = request_messages(request_prompt(item, "en"), item)
    content = messages[0]["content"]
    images = [entry for entry in content if entry["type"] == "image_url"]
    assert len(images) == len(item["frame_indices"]) + 1
    assert all(image["image_url"]["url"].startswith("data:image/png;base64,") for image in images)
    assert "RGB state index 0" in str(content)
    assert "Final target mask" in str(content)


@pytest.mark.parametrize("text", ["Turn right 15 degrees, then stop.", "Turn left 90 degrees, then stop.",
                                 "Turn left about a quarter turn, then stop."])
def test_natural_language_turn_direction_and_angle_are_not_semantically_judged(instruction_inputs, text):
    item = instruction_inputs[0]["episodes"][0]
    assert validate_response(text, item, "en") == text


def test_room_sequence_records_real_transitions_and_unknown_boundary_membership():
    rooms = [{"id": "a", "vertices": [[0, 0], [2, 0], [2, 2], [0, 2]]},
             {"id": "b", "vertices": [[2, 0], [4, 0], [4, 2], [2, 2]]}]
    result = room_sequence([[1, 1, 0, 0], [1.5, 1, 0, 0], [2, 1, 0, 0], [3, 1, 0, 0]], rooms)
    assert [item["room_id"] for item in result] == ["a", None, "b"]
    assert result[0]["start_state_index"] == 0 and result[0]["end_state_index"] == 1
    assert crosses_room_boundary(result, 0, 1) is False
    assert crosses_room_boundary(result, 0, 3) is None


def test_room_crossing_text_is_not_a_generation_gate(instruction_inputs):
    item = instruction_inputs[0]["episodes"][0]
    text = "Turn left, walk through the doorway, and stop near the desk."
    assert validate_response(text, item, "en") == text


def test_generation_retries_invalid_response_and_resumes_only_pending(instruction_inputs, tmp_path):
    inputs, _, _ = instruction_inputs
    output = tmp_path / "instructions"
    llm = FakeKimi(fail_first=True)
    first = generate_instructions(inputs, llm, output, episode_ids=["nav_test"])
    assert first["counts"] == {"generated": 1, "failed": 0, "skipped": 0, "pending": 1}
    assert len(llm.calls) == 2
    assert llm.calls[1][0][-2] == {"role": "assistant", "content": '{"wrong":"schema"}'}
    assert "failed validation" in llm.calls[1][0][-1]["content"]
    second = generate_instructions(inputs, llm, output)
    assert second["counts"]["generated"] == 2 and len(llm.calls) == 3
    assert second["episodes"]["nav_test"]["cached"]
    generate_instructions(inputs, llm, output)
    assert len(llm.calls) == 3
    records = [json.loads(line) for line in (output / "instructions.jsonl").read_text().splitlines()]
    assert len({record["instruction_id"] for record in records}) == 2
    assert all(record["validation"]["semantic_review"] == "not_performed" for record in records)
    assert all(not kwargs["json_mode"] for _, kwargs in llm.calls)
    assert all(kwargs["max_tokens"] == 4096 for _, kwargs in llm.calls)
    assert "do-not-leak" not in (output / "run.json").read_text()
    native = json.loads((output / "inst_img_sequence.json").read_text())
    assert native["nav_test"]["instruction"] == records[0]["instruction"]
    assert all("steps" not in row["response"] for row in records)


def test_failure_is_recorded_other_tasks_continue_and_failed_task_can_resume(instruction_inputs, tmp_path):
    inputs, _, _ = instruction_inputs
    output = tmp_path / "instructions"
    llm = FakeKimi(failing_ids=["nav_test"])
    report = generate_instructions(inputs, llm, output)
    assert report["status"] == "partial" and report["counts"]["failed"] == 1 and report["counts"]["generated"] == 1
    assert (output / "episodes/nav_test/failure.json").is_file()
    llm.failing_ids.clear()
    report = generate_instructions(inputs, llm, output)
    assert report["status"] == "complete" and report["counts"]["generated"] == 2
    assert len(llm.calls) == 4
    assert not (output / "episodes/nav_test/failure.json").exists()


def test_mismatched_runs_are_refused_and_corrupt_checkpoints_are_regenerated(instruction_inputs, tmp_path):
    inputs, _, _ = instruction_inputs
    output = tmp_path / "instructions"
    llm = FakeKimi()
    generate_instructions(inputs, llm, output)
    for options in ({"language": "zh"}, {"max_frames": 10}):
        with pytest.raises(ValueError, match="matching instruction run"):
            generate_instructions(inputs, llm, output, **options)
    assert len(llm.calls) == 2
    (output / "episodes/nav_test/instruction.json").write_text("{incomplete")
    generate_instructions(inputs, llm, output)
    assert len(llm.calls) == 3


def test_cached_route_target_association_is_checked(instruction_inputs, tmp_path):
    inputs = instruction_inputs[0]
    output = tmp_path / "instructions"
    llm = FakeKimi()
    generate_instructions(inputs, llm, output)
    path = output / "episodes/nav_test/instruction.json"
    record = json.loads(path.read_text())
    record["response"]["target_prim_path"] = "/World/Wrong"
    save_json(path, record)
    generate_instructions(inputs, llm, output)
    assert len(llm.calls) == 3
    assert json.loads(path.read_text())["response"]["target_prim_path"] != "/World/Wrong"


def test_invisible_goals_are_skipped_without_model_calls(instruction_inputs, tmp_path):
    _, base, tasks = instruction_inputs
    metadata = json.loads((base / "metadata.json").read_text())
    for item in metadata["episodes"]:
        item["goal_visibility"]["target_visible"] = False
    save_json(base / "metadata.json", metadata)
    inputs = load_instruction_inputs(base, tasks, 30)
    llm = FakeKimi()
    report = generate_instructions(inputs, llm, tmp_path / "skipped")
    assert report["counts"]["skipped"] == 2 and not llm.calls


def test_external_review_feedback_is_bound_to_known_episodes_and_run_identity(instruction_inputs, tmp_path):
    _, base, tasks = instruction_inputs
    path = tmp_path / "feedback.json"
    save_json(path, {"nav_test": "Approach the desk; do not claim to cross a doorway."})
    inputs = load_instruction_inputs(base, tasks, 30, path)
    item = next(item for item in inputs["episodes"] if item["episode"]["episode_id"] == "nav_test")
    assert "Approach the desk" in request_prompt(item, "en")
    assert str(path) in inputs["input_sha256"]
    save_json(path, {"unknown_episode": "Wrong task."})
    with pytest.raises(ValueError, match="Review feedback"):
        load_instruction_inputs(base, tasks, 30, path)


@pytest.mark.parametrize("damage", ["source", "alignment", "mask", "path", "resolution", "count"])
def test_loader_refuses_stale_or_malformed_observations(instruction_inputs, damage):
    _, base, tasks = instruction_inputs
    metadata = json.loads((base / "metadata.json").read_text())
    item = metadata["episodes"][0]
    frames_path = base / item["frames"]
    frames = [json.loads(line) for line in frames_path.read_text().splitlines()]
    if damage == "source":
        metadata["input_sha256"][str(tasks / "episodes.jsonl")] = "changed"
    elif damage == "alignment":
        frames[0]["action_to_next"] = 3
    elif damage == "mask":
        item["goal_visibility"]["visible_pixels"] += 1
    elif damage == "path":
        frames[0]["rgb"] = "../../../../outside.png"
    elif damage == "resolution":
        Image.new("RGB", (16, 16)).save(frames_path.parent / frames[0]["rgb"])
    else:
        item["frame_count"] += 1
    save_json(base / "metadata.json", metadata)
    frames_path.write_text("\n".join(json.dumps(frame) for frame in frames) + "\n")
    with pytest.raises(ValueError):
        load_instruction_inputs(base, tasks, 30)
