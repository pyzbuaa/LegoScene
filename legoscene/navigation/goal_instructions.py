"""VLNTube target-caption/template-fusion pipeline with navigation-only goals."""

import json
from pathlib import Path
import re

from openai import OpenAIError
from PIL import Image, ImageStat

from ..assets.artvip import file_hash
from .instruction_prompts import CAPTION_GENERATION_PROMPT, REWRITE_PROMPT_FUSION, smart_templates_v4
from .instructions import checkpoint, image_messages, instruction_model, validate_response
from .sampling import identity


STYLES = {"formal", "natural", "casual"}
PROMPT_VERSION = "legoscene.vlntube_goal_instruction.v1.navigation_only"


def goal_templates(item):
    target = item["target"]["category"].replace("_", " ").strip()
    goal = item["episode"]["relational_goal"]
    reference = goal["reference_category"].replace("_", " ").strip()
    location = item["target"]["room_id"].replace("_", " ").strip()
    relation = "near" if goal["relation"] == "out of" else goal["relation"]
    verb, participle = ("contains", "containing") if relation == "contain" else ("is " + relation, relation)
    action = "approach the " + target
    pronoun = "them" if target == "person" else "it"
    instructions = []
    for template in smart_templates_v4:
        text = template.format(action_with_target_capitalized=action.capitalize(), action_with_target=action,
                               action_with_pronoun="stop near " + pronoun, target=target, reference=reference,
                               location=location, rel_verb_phrase=verb, rel_participle_phrase=participle)
        if "stop near" not in text.lower():
            text += " Stop near the " + target + "."
        instructions.append(text)
    return instructions


def validate_styles(raw):
    value = json.loads(raw)
    if (not isinstance(value, dict) or set(value) != STYLES
            or any(not isinstance(text, str) or not text.strip() for text in value.values())):
        raise ValueError("Goal fusion requires nonempty formal, natural and casual instructions")
    return {key: text.strip() for key, text in value.items()}


def is_image_problematic(path):
    with Image.open(path) as image:
        stat = ImageStat.Stat(image.convert("L"))
    return stat.stddev[0] < 10 or stat.mean[0] > 245


def generate_goal_instructions(inputs, llm, output_directory, *, language="en", episode_ids=None):
    if language not in {"en", "zh"}:
        raise ValueError("Unsupported instruction language")
    output = Path(output_directory).resolve()
    work = output / "goal_enhancement"
    model = instruction_model(llm)
    run = {"schema_version": "legoscene.navigation_goal_instructions.v1", "prompt_version": PROMPT_VERSION,
           "prompt_sha256": identity([CAPTION_GENERATION_PROMPT, REWRITE_PROMPT_FUSION, smart_templates_v4]),
           "language": language, "model": model, "input_sha256": inputs["input_sha256"]}
    run["identity"] = identity(run)
    if (work / "run.json").exists() and json.loads((work / "run.json").read_text()) != run:
        raise ValueError("Output is not a matching goal instruction run; use a new output directory")
    checkpoint(work / "run.json", run)
    for path, checksum in inputs["input_sha256"].items():
        if file_hash(Path(path)) != checksum:
            raise ValueError(f"Input changed before goal instruction generation: {path}")
    available = {item["episode"]["episode_id"] for item in inputs["episodes"]}
    if episode_ids and set(episode_ids) - available:
        raise ValueError("Unknown requested episode ID")
    groups, skipped = {}, {}
    for item in inputs["episodes"]:
        episode = item["episode"]
        goal = episode.get("relational_goal", {})
        if "skip_reason" in item:
            skipped[episode["episode_id"]] = item["skip_reason"]
            continue
        if (not episode.get("goal_id") or not item["target"].get("category")
                or not item["target"].get("room_id") or not goal.get("reference_category")
                or not goal.get("reference_id") or not goal.get("relation")):
            skipped[episode["episode_id"]] = "missing_relational_goal_metadata"
            continue
        key = episode["goal_id"]
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key):
            raise ValueError("Invalid goal ID")
        if key in groups and groups[key][0]["episode"]["relational_goal"] != goal:
            raise ValueError(f"Conflicting metadata for relationship goal: {key}")
        groups.setdefault(key, []).append(item)
    templates, outcomes, records = {}, {}, {}
    for key, items in groups.items():
        item = items[0]
        episode, target = item["episode"], item["target"]
        goal = episode["relational_goal"]
        base = {"goal_id": key, "instruction": goal_templates(item), "language": language,
                "room": target["room_id"], "target_prim_path": episode["target_prim_path"],
                "episode_ids": [row["episode"]["episode_id"] for row in items],
                "goal": {"object_1_id": episode["target_prim_path"], "object_2_id": goal["reference_id"],
                         "object_1_relation_to_2": goal["relation"],
                         "object_2_relation_to_1": goal.get("reverse_relation")}}
        templates[key] = base
        folder = work / "goals" / key
        record_path, caption_path = folder / "instruction.json", folder / "caption.json"
        if record_path.is_file():
            try:
                cached = json.loads(record_path.read_text())
                styles = validate_styles(json.dumps(cached["augmented_instructions"]))
                if (cached["run_identity"] != run["identity"]
                        or any(cached.get(field) != value for field, value in base.items())):
                    raise ValueError("Cached goal instruction identity mismatch")
                records[key] = {**cached, "augmented_instructions": styles}
                outcomes[key] = {"status": "generated", "cached": True}
                continue
            except (ValueError, KeyError):
                pass
        if episode_ids and not set(base["episode_ids"]).intersection(episode_ids):
            outcomes[key] = {"status": "pending"}
            continue
        folder.mkdir(parents=True, exist_ok=True)
        reference = item["images"][-1]
        caption = None
        if caption_path.is_file():
            try:
                saved = json.loads(caption_path.read_text())
                if saved["run_identity"] == run["identity"]:
                    caption = validate_response(saved["caption"], item, language)
            except (ValueError, KeyError):
                pass
        errors = []
        for _ in range(2):
            try:
                if caption is None:
                    if is_image_problematic(reference):
                        caption = "Image is problematic (e.g., black/white/blurry)."
                    else:
                        prompt = CAPTION_GENERATION_PROMPT.format(room_id=base["room"],
                            target_object_name=target["category"], reference_object_name=goal["reference_category"])
                        prompt += "\nRespond in " + ("Chinese." if language == "zh" else "English.")
                        checkpoint(folder / "caption_request.json", {"prompt": prompt, "image": str(reference)})
                        raw = llm.chat(image_messages(prompt, [("Goal reference image", reference),
                                       ("Goal instance mask", item["goal_mask"])]),
                                       max_tokens=model["max_tokens"], json_mode=False)
                        number = len(list(folder.glob("caption_response_*.txt"))) + 1
                        (folder / f"caption_response_{number:03d}.txt").write_text(raw, encoding="utf-8")
                        caption = validate_response(raw, item, language)
                    checkpoint(caption_path, {"caption": caption, "reference_image": str(reference),
                                             "run_identity": run["identity"]})
                prompt = REWRITE_PROMPT_FUSION.format(instructions_text="\n".join(base["instruction"]), image_caption=caption)
                if language == "zh":
                    prompt = prompt.replace("in English", "in Chinese")
                prompt += ("\nAll three instructions must end with arrival and stopping near the target. "
                           "Do not request sitting, opening, picking up, touching or any object interaction.")
                if errors:
                    prompt += "\nPrevious output failed validation: " + errors[-1]
                checkpoint(folder / "fusion_request.json", {"prompt": prompt})
                raw = llm.chat([{"role": "user", "content": prompt}], max_tokens=model["max_tokens"], json_mode=True)
                number = len(list(folder.glob("fusion_response_*.txt"))) + 1
                (folder / f"fusion_response_{number:03d}.txt").write_text(raw, encoding="utf-8")
                styles = validate_styles(raw)
                for path, checksum in inputs["input_sha256"].items():
                    if file_hash(Path(path)) != checksum:
                        raise ValueError(f"Input changed during goal instruction generation: {path}")
                record = {**base, "caption": caption, "goal_reference_image": str(reference),
                          "augmented_instructions": styles, "run_identity": run["identity"],
                          "semantic_review": "not_performed"}
                checkpoint(record_path, record)
                (folder / "failure.json").unlink(missing_ok=True)
                records[key] = record
                outcomes[key] = {"status": "generated", "cached": False}
                print(f"[Goal instructions] Generated {key}", flush=True)
                break
            except (OpenAIError, ValueError, OSError) as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                checkpoint(folder / "failure.json", {"goal_id": key, "errors": errors})
                outcomes[key] = {"status": "failed", "errors": errors}
    checkpoint(output / "goal_inst.json", templates)
    checkpoint(output / "goal_inst_aug_enhance.json", records)
    counts = {name: sum(row["status"] == name for row in outcomes.values()) for name in ("generated", "failed", "pending")}
    counts["skipped"] = len(skipped)
    report = {"schema_version": run["schema_version"], "run_identity": run["identity"], "counts": counts,
              "status": "complete" if not counts["failed"] and not counts["pending"] else "partial",
              "goals": outcomes, "skipped_episodes": skipped, "semantic_review": "not_performed"}
    checkpoint(output / "goal_enhancement_report.json", report)
    return report
