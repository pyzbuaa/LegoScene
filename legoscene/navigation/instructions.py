"""Generate grounded route instructions with the configured multimodal KIMI client."""

import base64
import json
from pathlib import Path

import numpy as np
from openai import OpenAIError
from PIL import Image
from shapely.geometry import Point, Polygon

from ..assets.artvip import file_hash
from ..scene.common import save_json
from .action_planner import ACTION_NAMES
from .config import ObservationConfig
from .observations import load_observation_inputs
from .sampling import identity
from .instruction_prompts import VLN_PROMPT_IMAGE_SEQUENCE


PROMPT_VERSION = "legoscene.navigation_instruction.v6.vlntube"
PROMPT = VLN_PROMPT_IMAGE_SEQUENCE + """

Write in {language}. Return only one complete natural-language navigation instruction.
Do not return JSON, annotation records, frame indices, internal IDs or an explanation.
Use natural landmark-based sentences. Combine minor steering corrections; do not recite every
0.25m movement or every small turn. Describe the important direction changes in their true order.
The route facts are auxiliary movement constraints, not text to copy into the instruction.
Use the post-turn frames to describe the resulting facing direction. A landmark seen during a turn
is not necessarily ahead when the turn ends. Only describe room transitions supported by room_sequence;
room labels are internal identifiers, not evidence of a room's visible function.
Use visible landmarks and appearances. The final mask identifies the goal; do not mention the mask.
Stop near that goal at the saved endpoint, without touching, opening or manipulating it.
If review_feedback is supplied, use those externally reviewed facts to correct earlier errors.
Route facts:
{facts}
"""


def route_segments(episode):
    actions, states = episode["actions"], episode["reference_states"]
    segments = []
    start = 0
    for end in range(1, len(actions) + 1):
        if end < len(actions) and actions[end] == actions[start]:
            continue
        action = actions[start]
        distance = sum(float(np.linalg.norm(np.subtract(states[i + 1][:3], states[i][:3]))) for i in range(start, end))
        angle = sum(float((states[i + 1][3] - states[i][3] + np.pi) % (2 * np.pi) - np.pi) for i in range(start, end))
        segments.append({"segment_id": len(segments), "action": ACTION_NAMES[action], "action_count": end - start,
                         "start_state_index": start, "end_state_index": end,
                         "distance_m": round(distance, 4), "turn_deg": round(float(np.degrees(angle)), 3)})
        start = end
    return segments


def select_frames(frame_count, segments, max_frames):
    if frame_count < 2 or max_frames < 2 or max_frames > 30:
        raise ValueError("max_frames must be between 2 and 30")
    if frame_count <= max_frames:
        return list(range(frame_count))
    selected = {0, frame_count - 1}
    turns = sorted((s for s in segments if s["action"].startswith("turn_")), key=lambda s: -abs(s["turn_deg"]))
    for segment in turns:
        for index in (segment["start_state_index"], segment["end_state_index"]):
            if len(selected) < max_frames:
                selected.add(index)
    # Split the largest remaining temporal gap, retaining the first and final states.
    while len(selected) < max_frames:
        ordered = sorted(selected)
        a, b = max(zip(ordered, ordered[1:]), key=lambda pair: pair[1] - pair[0])
        selected.add((a + b) // 2)
    return sorted(selected)


def room_sequence(states, rooms):
    polygons = [(room["id"], Polygon(room["vertices"])) for room in rooms]
    sequence = []
    for index, state in enumerate(states):
        matches = [name for name, polygon in polygons if polygon.covers(Point(state[:2]))]
        room_id = matches[0] if len(matches) == 1 else None
        if sequence and sequence[-1]["room_id"] == room_id:
            sequence[-1]["end_state_index"] = index
        else:
            sequence.append({"room_id": room_id, "start_state_index": index, "end_state_index": index})
    return sequence


def crosses_room_boundary(sequence, low, high):
    rooms = [item["room_id"] for item in sequence
             if item["start_state_index"] <= high and item["end_state_index"] >= low]
    return None if None in rooms else len(set(rooms)) > 1


def local_file(base, relative):
    path = (base / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(base.resolve()):
        raise ValueError("Observation file path escapes its directory")
    return path


def checkpoint(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_json(temporary, value)
    temporary.replace(path)


def load_instruction_inputs(observations_directory, tasks_directory, max_frames, feedback_path=None):
    base, tasks = Path(observations_directory).resolve(), Path(tasks_directory).resolve()
    metadata_path = base / "metadata.json"
    report = json.loads(metadata_path.read_text())
    if report.get("schema_version") != "legoscene.navigation_observations.v1" or report.get("status") != "complete":
        raise ValueError("Instructions require completed navigation_observations.v1")
    config = ObservationConfig.model_validate(report["config"])
    if config.identity() != report["config_sha256"]:
        raise ValueError("Observation configuration hash mismatch")
    inputs = load_observation_inputs(tasks, config)
    rooms = json.loads(Path(inputs["metadata"]["scene_json"]).read_text())["rooms"]
    for path, checksum in inputs["input_sha256"].items():
        if report["input_sha256"].get(path) != checksum:
            raise ValueError(f"Observation source changed: {path}")
    targets_path = tasks / "targets.json"
    targets = {item["instance_id"]: item for item in json.loads(targets_path.read_text())}
    observations = {item["episode_id"]: item for item in report["episodes"]}
    if len(observations) != len(report["episodes"]) or set(observations) != {e["episode_id"] for e in inputs["episodes"]}:
        raise ValueError("Observation episode IDs do not match task episodes")
    hashes = {**inputs["input_sha256"], str(metadata_path): file_hash(metadata_path), str(targets_path): file_hash(targets_path)}
    prepared = []
    for episode in inputs["episodes"]:
        observation = observations[episode["episode_id"]]
        visibility = observation["goal_visibility"]
        if visibility["target_prim_path"] != episode["target_prim_path"]:
            raise ValueError("Observation target differs from the task target")
        eligible = (visibility.get("checked") is True and visibility.get("target_visible") is True
                    and visibility["visible_pixels"] >= config.goal_min_visible_pixels)
        if not eligible:
            prepared.append({"episode": episode, "skip_reason": "goal_visibility_not_passed"})
            continue
        frames_path = local_file(base, observation["frames"])
        hashes[str(frames_path)] = file_hash(frames_path)
        frames = [json.loads(line) for line in frames_path.read_text().splitlines() if line.strip()]
        if len(frames) != len(episode["reference_states"]) or len(frames) != observation["frame_count"]:
            raise ValueError("Observation frame count does not match trajectory states")
        for index, frame in enumerate(frames):
            action = episode["actions"][index] if index < len(episode["actions"]) else None
            if (frame["state_index"] != index or frame["action_to_next"] != action
                    or not np.allclose(frame["body_state"], episode["reference_states"][index], rtol=0, atol=1e-9)):
                raise ValueError("Observation frames are not aligned with the saved actions/states")
        segments = route_segments(episode)
        indices = select_frames(len(frames), segments, max_frames)
        images = [local_file(frames_path.parent, frames[index]["rgb"]) for index in indices]
        mask_path = local_file(base, observation["goal_mask"])
        for path in [*images, mask_path]:
            with Image.open(path) as image:
                if image.size != config.camera.resolution:
                    raise ValueError("Observation image size differs from camera configuration")
                image.verify()
            hashes[str(path)] = file_hash(path)
        with Image.open(mask_path) as image:
            mask = np.asarray(image.convert("L")) > 0
        if int(mask.sum()) != visibility["visible_pixels"]:
            raise ValueError("Goal mask does not match the reported visible pixel count")
        target = targets[episode["target_instance_id"]]
        if target["prim_path"] != episode["target_prim_path"]:
            raise ValueError("Target metadata differs from the episode target")
        target_context = {key: target.get(key) for key in ("category", "object_name", "room_id")}
        if "relational_goal" in episode:
            target_context["relational_goal"] = episode["relational_goal"]
        prepared.append({"episode": episode, "segments": segments, "frame_indices": indices, "images": images,
                         "goal_mask": mask_path, "room_sequence": room_sequence(episode["reference_states"], rooms),
                         "target": target_context})
    if feedback_path is not None:
        path = Path(feedback_path).resolve()
        feedback = json.loads(path.read_text())
        if (not isinstance(feedback, dict) or set(feedback) - set(observations)
                or any(not isinstance(value, str) or not value.strip() for value in feedback.values())):
            raise ValueError("Review feedback must map known episode IDs to nonempty factual notes")
        hashes[str(path)] = file_hash(path)
        for item in prepared:
            item["review_feedback"] = feedback.get(item["episode"]["episode_id"])
    return {"episodes": prepared, "input_sha256": hashes}


def validate_response(raw, item, language):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Return a nonempty natural-language instruction")
    text = raw.strip()
    if text.startswith(("{", "[", "```")):
        raise ValueError("Return instruction text only, without JSON or code fences")
    if item["episode"]["episode_id"] in text or "/World/" in text:
        raise ValueError("Instruction text contains internal identifiers")
    return text


def request_prompt(item, language):
    episode = item["episode"]
    segments = [dict(segment) for segment in item["segments"]]
    for segment in segments:
        segment["crosses_room_boundary"] = crosses_room_boundary(
            item["room_sequence"], segment["start_state_index"], segment["end_state_index"])
    facts = {"episode_id": episode["episode_id"], "target_prim_path": episode["target_prim_path"],
             "target": item["target"], "segments": segments, "room_sequence": item["room_sequence"],
             "supplied_rgb_state_indices": item["frame_indices"], "review_feedback": item.get("review_feedback")}
    return PROMPT.format(language={"en": "English", "zh": "Chinese"}[language], facts=json.dumps(facts, ensure_ascii=False))


def image_messages(prompt, labeled_images):
    content = [{"type": "text", "text": prompt}]
    for label, path in labeled_images:
        content.append({"type": "text", "text": label})
        encoded = base64.b64encode(path.read_bytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
    return [{"role": "user", "content": content}]


def request_messages(prompt, item):
    return image_messages(prompt, [(f"RGB state index {i}", path) for i, path in zip(item["frame_indices"], item["images"])]
                          + [("Final target mask, aligned with the last RGB frame", item["goal_mask"])])


def instruction_model(llm):
    return {"name": llm.model_name, "thinking": llm.thinking, "temperature": llm.temperature,
            "max_tokens": min(4096, llm.max_tokens),
            "endpoint_sha256": identity(llm._client_kwargs["base_url"])}


def generate_instructions(inputs, llm, output_directory, *, language="en", max_frames=30, episode_ids=None):
    if language not in ("en", "zh"):
        raise ValueError("Unsupported instruction language")
    output = Path(output_directory).resolve()
    validation = {"natural_language_text": True, "target_identity": True, "semantic_review": "not_performed"}
    model = instruction_model(llm)
    run = {"schema_version": "legoscene.navigation_instructions.v1", "prompt_version": PROMPT_VERSION,
           "prompt_sha256": identity(PROMPT), "language": language, "max_frames": max_frames,
           "model": model, "input_sha256": inputs["input_sha256"]}
    run["identity"] = identity(run)
    ids = {item["episode"]["episode_id"] for item in inputs["episodes"]}
    if episode_ids and set(episode_ids) - ids:
        raise ValueError("Unknown requested episode ID")
    if output.exists():
        if not (output / "run.json").is_file() or json.loads((output / "run.json").read_text()) != run:
            raise ValueError("Output is not a matching instruction run; use a new output directory")
    else:
        output.mkdir(parents=True)
        checkpoint(output / "run.json", run)
    outcomes = {}
    for item in inputs["episodes"]:
        episode_id = item["episode"]["episode_id"]
        folder = output / "episodes" / episode_id
        record_path = folder / "instruction.json"
        if "skip_reason" in item:
            outcomes[episode_id] = {"status": "skipped", "reason": item["skip_reason"]}
            continue
        instruction_id = "inst_" + identity([run["identity"], episode_id])[7:31]
        if record_path.is_file():
            try:
                cached = json.loads(record_path.read_text())
                validated = validate_response(cached["response"]["instruction"], item, language)
                if (cached["instruction_id"] != instruction_id or cached["run_identity"] != run["identity"]
                        or cached["episode_id"] != episode_id or cached["response"]["episode_id"] != episode_id
                        or cached["response"]["target_prim_path"] != item["episode"]["target_prim_path"]
                        or cached["language"] != language or cached["frame_indices"] != item["frame_indices"]
                        or cached["instruction"] != validated
                        or cached["num_original_frames"] != len(item["episode"]["reference_states"])
                        or cached["sequence_path"] != str(item["images"][0].parent)):
                    raise ValueError("Cached instruction identity/text mismatch")
                if cached.get("validation") != validation:
                    cached["validation"] = dict(validation)
                    checkpoint(record_path, cached)
                outcomes[episode_id] = {"status": "generated", "cached": True, "record": cached}
                continue
            except (ValueError, KeyError):
                pass
        if episode_ids and episode_id not in episode_ids:
            outcomes[episode_id] = {"status": "pending"}
            continue
        folder.mkdir(parents=True, exist_ok=True)
        prompt = request_prompt(item, language)
        checkpoint(folder / "request.json", {"prompt_version": PROMPT_VERSION, "prompt": prompt,
                  "frame_indices": item["frame_indices"], "images": list(map(str, item["images"])), "goal_mask": str(item["goal_mask"])})
        failure_path = folder / "failure.json"
        errors = json.loads(failure_path.read_text())["errors"] if failure_path.is_file() else []
        responses = sorted(folder.glob("response_*.txt"))
        previous_raw = responses[-1].read_text() if errors and responses else None
        for attempt in range(2):
            try:
                messages = request_messages(prompt, item)
                if errors:
                    if previous_raw is not None:
                        messages.append({"role": "assistant", "content": previous_raw})
                    messages.append({"role": "user", "content": "Previous output failed validation: " + errors[-1]
                                     + ". Return only the corrected natural-language instruction, without JSON."})
                raw = llm.chat(messages, max_tokens=model["max_tokens"], json_mode=False)
                previous_raw = raw
                number = len(list(folder.glob("response_*.txt"))) + 1
                (folder / f"response_{number:03d}.txt").write_text(raw, encoding="utf-8")
                response = validate_response(raw, item, language)
                for path, checksum in inputs["input_sha256"].items():
                    if file_hash(Path(path)) != checksum:
                        raise ValueError(f"Input changed during instruction generation: {path}")
                record = {"instruction_id": instruction_id, "episode_id": episode_id, "language": language,
                          "instruction": response, "response": {"episode_id": episode_id,
                              "target_prim_path": item["episode"]["target_prim_path"], "instruction": response},
                          "sequence_path": str(item["images"][0].parent),
                          "num_original_frames": len(item["episode"]["reference_states"]),
                          "frame_indices": item["frame_indices"], "route_segments": item["segments"],
                          "prompt_version": PROMPT_VERSION, "model": model, "run_identity": run["identity"],
                          "validation": dict(validation)}
                checkpoint(record_path, record)
                (folder / "failure.json").unlink(missing_ok=True)
                outcomes[episode_id] = {"status": "generated", "cached": False, "record": record}
                print(f"[Instructions] Generated {episode_id}", flush=True)
                break
            except (OpenAIError, ValueError, OSError) as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                checkpoint(folder / "failure.json", {"episode_id": episode_id, "errors": errors})
                outcomes[episode_id] = {"status": "failed", "errors": errors}
    records = [item["record"] for item in outcomes.values() if item["status"] == "generated"]
    temporary = output / "instructions.jsonl.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(output / "instructions.jsonl")
    checkpoint(output / "inst_img_sequence.json", {record["episode_id"]: {
        "sequence_path": record["sequence_path"], "instruction": record["instruction"],
        "num_original_frames": record["num_original_frames"],
        "num_sampled_frames": len(record["frame_indices"])} for record in records})
    counts = {name: sum(item["status"] == name for item in outcomes.values()) for name in ("generated", "failed", "skipped", "pending")}
    report = {"schema_version": run["schema_version"], "run_identity": run["identity"], "counts": counts,
              "status": "complete" if not counts["failed"] and not counts["pending"] else "partial",
              "semantic_review": "not_performed", "episodes": {key: {k: v for k, v in item.items() if k != "record"} for key, item in outcomes.items()}}
    checkpoint(output / "generation_report.json", report)
    return report
