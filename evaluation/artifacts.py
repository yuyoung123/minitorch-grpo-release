"""Small artifact IO helpers; importing them does not configure CLI environments."""

import hashlib
import json
import os
from pathlib import Path

CHECKPOINT_RECORD = Path(".cache/qwen3-0.6b-checkpoint.json")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path):
    # File iteration splits only physical newlines. str.splitlines() also splits
    # embedded Unicode separators in GSM8K questions, corrupting valid JSON.
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_identity(record):
    return {key: record[key] for key in ("model", "revision", "sha256")}


def verify_files(directory, hashes):
    """Verify rooted artifact names, allowing normal Hub file symlinks."""
    root = Path(directory).resolve()
    for name, expected in hashes.items():
        path = Path(os.path.abspath(root / name))
        if not path.is_relative_to(root):
            raise ValueError(f"Artifact path leaves its directory: {name}")
        if file_hash(path) != expected:
            raise ValueError(f"Artifact file changed: {name}")


def validate_resume(output, metadata, source_hashes, selected_ids):
    """Validate every immutable input before callers write any run metadata.

    Resume under changed source is refused rather than silently mixing runs.
    Old evidence remains readable by the audit command, not rewritten here.
    """
    output = Path(output)
    for name, expected in metadata.items():
        path = output / name
        if not path.is_file() or read_json(path) != expected:
            raise ValueError(f"Resume metadata differs: {name}")
    environment = read_json(output / "environment.json")
    if environment.get("source_sha256") != source_hashes:
        raise ValueError(
            "Resume source differs; use the original source or a fresh run"
        )
    prediction_file = output / "baseline_predictions.jsonl"
    predictions = read_jsonl(prediction_file) if prediction_file.exists() else []
    ids = [row["id"] for row in predictions]
    if len(ids) > len(selected_ids) or ids != selected_ids[: len(ids)]:
        raise ValueError("Existing predictions do not form the selected ID prefix")
    return predictions
