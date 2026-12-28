"""Small, simulator-free stage identities and file validation helpers."""
import hashlib
import json
import re
from pathlib import Path


def read(path):
    def reject(value):
        raise ValueError(f"Nonfinite JSON number: {value}")
    return json.loads(Path(path).read_text(), parse_constant=reject)


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_lines(path, values):
    with Path(path).open("x") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"Invalid episode/route ID: {value}")
    return value


def local_file(base, relative):
    base = Path(base).resolve()
    result = (base / relative).resolve()
    if Path(relative).is_absolute() or not result.is_relative_to(base):
        raise ValueError("Stage path escapes its directory")
    return result


def verify_files(hashes):
    for path, expected in hashes.items():
        if file_hash(path) != expected:
            raise ValueError(f"Input changed after stage creation: {path}")


def seal(value):
    return dict(value, identity=identity(value))


def verify_identity(value, schema):
    if value.get("schema_version") != schema or identity({k: v for k, v in value.items() if k != "identity"}) != value.get("identity"):
        raise ValueError(f"Invalid {schema} identity")
    return value
