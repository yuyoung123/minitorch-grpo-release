"""Freeze upstream revisions and create a train-only validation split."""

import json
from pathlib import Path

from evaluation.artifacts import file_hash, read_jsonl, write_json, write_jsonl
from evaluation.gsm8k_protocol import SYSTEM_PROMPT, parse_answer, split_ids


def prepare(config, destination):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    dest = Path(destination)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError(f"Refusing to overwrite prepared data: {dest}")
    api = HfApi()
    model_revision = api.model_info(config.model).sha
    dataset_revision = api.dataset_info(config.dataset).sha
    # No test split is requested or used by this pipeline.
    dataset = load_dataset(
        config.dataset,
        "main",
        split="train",
        revision=dataset_revision,
        data_files={"train": "main/train-*.parquet"},
    )
    train_ids, val_ids = split_ids(
        len(dataset), config.validation_size, config.split_seed
    )
    dest.mkdir(parents=True, exist_ok=True)
    for name, ids in (("train", train_ids), ("validation", val_ids)):
        rows = []
        for index in ids:
            row = dataset[index]
            if parse_answer(row["answer"]) is None:
                raise ValueError(f"Invalid gold answer at training row {index}")
            rows.append(
                {"id": index, "question": row["question"], "answer": row["answer"]}
            )
        write_jsonl(dest / f"{name}.jsonl", rows)
    write_json(
        dest / "manifest.json",
        {
            "model": config.model,
            "model_revision": model_revision,
            "dataset": config.dataset,
            "dataset_revision": dataset_revision,
            "split_seed": config.split_seed,
            "validation_size": config.validation_size,
            "source_split": "train",
            "source_size": len(dataset),
            "sha256": {
                name: file_hash(dest / name)
                for name in ("train.jsonl", "validation.jsonl")
            },
        },
    )
    print(
        f"Prepared {len(train_ids)} train / {len(val_ids)} validation examples in {dest}"
    )


def load_prepared(config, directory, tokenizer):
    from datasets import Dataset

    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    for key in ("model", "dataset", "split_seed", "validation_size"):
        if manifest[key] != getattr(config, key):
            raise ValueError(f"Prepared data does not match config: {key}")
    for name, expected in manifest["sha256"].items():
        if file_hash(root / name) != expected:
            raise ValueError(f"Prepared data has changed: {name}")
    results = []
    for name, limit in (
        ("train", config.train_limit),
        ("validation", config.eval_limit),
    ):
        rows = read_jsonl(root / f"{name}.jsonl")
        if limit > len(rows):
            raise ValueError(
                f"Requested {limit} {name} examples, only {len(rows)} available"
            )
        selected = []
        for row in rows[:limit]:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["question"]},
            ]
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if (
                len(tokenizer.encode(prompt, add_special_tokens=False))
                > config.max_prompt_length
            ):
                raise ValueError(
                    f"Prompt {row['id']} exceeds max_prompt_length; increase it explicitly"
                )
            selected.append({**row, "prompt": prompt})
        results.append(Dataset.from_list(selected))
    return *results, manifest
