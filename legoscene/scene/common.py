"""Persist model inputs, responses and validated planning results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def ask_json(llm, prompt, path, validate, *, images=(), attempts=3):
    """Reuse only identical saved requests; repair invalid plans with concrete errors."""
    path = Path(path)
    identity = hashlib.sha256(prompt.encode())
    identity.update(str(getattr(llm, "model_name", "")).encode())
    identity.update(str(getattr(llm, "thinking", None)).encode())
    for image in images:
        identity.update(Path(image).read_bytes())
    fingerprint = identity.hexdigest()
    receipt = path.with_suffix(".request.json")
    cached_error = None
    if path.is_file() and receipt.is_file():
        if json.loads(receipt.read_text())["sha256"] == fingerprint:
            result = json.loads(path.read_text())
            try:
                validate(result)
            except (ValueError, TypeError, KeyError) as exc:
                cached_error = str(exc)
            else:
                return result
    import base64

    content = [{"type": "text", "text": prompt}]
    for image in images:
        encoded = base64.b64encode(Path(image).read_bytes()).decode()
        content.append(
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}
        )
    messages = [{"role": "user", "content": content}]
    if cached_error is not None:
        messages += [{"role": "assistant", "content": json.dumps(result, ensure_ascii=False)},
                     {"role": "user", "content": "The saved plan failed validation: " + cached_error
                      + ". Correct the plan; return only complete valid JSON."}]
    errors = []
    for attempt in range(attempts):
        raw = llm.chat(messages)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(f".raw{attempt}.txt").write_text(raw, encoding="utf-8")
        try:
            text = raw.strip()
            if "```json" in text:
                text = text.split("```json", 1)[1].split("```", 1)[0]
            elif text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0]
            result = json.loads(text)
            validate(result)
        except (ValueError, TypeError, KeyError) as exc:
            errors.append(str(exc))
            messages += [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": "The plan failed validation: "
                    + str(exc)
                    + ". Correct the plan; return only complete valid JSON.",
                },
            ]
            continue
        save_json(path, result)
        save_json(
            receipt, {"sha256": fingerprint, "prompt": prompt, "images": list(map(str, images))}
        )
        return result
    raise ValueError(f"Planning failed for {path}: {errors}")
