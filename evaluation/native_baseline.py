"""Audit reuse of complete frozen-base native validation across training seeds."""

import json
import shutil
from pathlib import Path

from evaluation.artifacts import file_hash, read_jsonl
from evaluation.gsm8k import prediction_record
from evaluation.native_grpo import write_json


def reuse_full_baseline(
    source, training_contract, model_identity, rows, tokenizer, output, batch_size
):
    source, output = Path(source), Path(output)
    protocol = json.loads((source / "contract.json").read_text(encoding="utf-8"))
    old = protocol["training_contract"]
    provenance = json.loads(
        (source / "preview-provenance.json").read_text(encoding="utf-8")
    )
    training = Path(provenance["source"])
    if json.loads((training / "contract.json").read_text(encoding="utf-8")) != old:
        raise ValueError("Baseline source training contract differs")
    identity = json.loads((training / "environment.json").read_text(encoding="utf-8"))[
        "model_identity"
    ]
    if identity != model_identity:
        raise ValueError("Baseline frozen model identity differs")
    for key in ("precision", "prompt", "enable_thinking"):
        if old[key] != training_contract[key]:
            raise ValueError("Baseline protocol differs: " + key)
    normalize = lambda values: {str(Path(k).resolve()): v for k, v in values.items()}
    if normalize(old["data_sha256"]) != normalize(training_contract["data_sha256"]):
        raise ValueError("Baseline data identity differs")
    if (
        not protocol["greedy"]
        or protocol["completion_cap"]
        != training_contract["settings"]["completion_tokens"]
        or protocol["new_sample_batch_size"] != batch_size
        or protocol["preview_batch_size"] != 4
    ):
        raise ValueError("Baseline decoding or batch protocol differs")
    records = read_jsonl(source / "before.jsonl")
    if (
        not rows
        or len(records) != len(rows)
        or protocol["validation_ids"] != [r["id"] for r in rows]
        or len({r["id"] for r in records}) != len(records)
    ):
        raise ValueError("Baseline incomplete or validation IDs differ")
    for example, record in zip(rows, records):
        if prediction_record(example, record["completion_ids"], tokenizer) != record:
            raise ValueError("Baseline independent scoring/token audit failed")
    path = output / "before.jsonl"
    existing = read_jsonl(path) if path.exists() else []
    if existing != records[: len(existing)]:
        raise ValueError("Existing baseline prefix differs")
    if len(existing) != len(records):
        shutil.copyfile(source / "before.jsonl", path)
    write_json(
        output / "baseline-provenance.json",
        {
            "source": str(source.resolve()),
            "predictions_sha256": file_hash(source / "before.jsonl"),
            "source_contract_sha256": file_hash(source / "contract.json"),
            "source_training_contract_sha256": file_hash(training / "contract.json"),
            "examples": len(records),
            "frozen_model_identity_verified": True,
            "all_records_independently_rescored": True,
            "note": "Training seed/initial adapters may differ; before is explicitly the frozen dense base. Model bytes, masks/prompt, validation IDs, length and original preview/new-batch partition agree.",
        },
    )
    return records
