"""Shared prompt, resumable decoding and paired metrics for native GRPO CLIs."""

import json
from pathlib import Path

import numpy as np

from evaluation.artifacts import file_hash, read_jsonl
from evaluation.gsm8k import prediction_metrics, prediction_record
from evaluation.gsm8k_protocol import SYSTEM_PROMPT
from minitorch.model_state import frozen


def source_hashes(*entrypoints):
    """Include shared protocol modules when guarding resumable CLI artifacts."""
    paths = [
        *Path("minitorch").glob("*.py"),
        *Path("evaluation").glob("*.py"),
        *(Path(path) for path in entrypoints),
    ]
    return {str(path): file_hash(path) for path in sorted(set(paths))}


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def prompt_tokens(tokenizer, row):
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["question"]},
        ],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def paired_summary(before, after, seed=11868):
    if not before or len({r["id"] for r in before}) != len(before):
        raise ValueError("Nonempty unique paired IDs required")
    if [r["id"] for r in before] != [r["id"] for r in after]:
        raise ValueError("Unpaired IDs")
    b = np.asarray([r["correct"] for r in before], np.float64)
    a = np.asarray([r["correct"] for r in after], np.float64)
    rng = np.random.default_rng(seed)
    bootstrap = (a - b)[rng.integers(0, len(b), size=(10000, len(b)))].mean(1)
    return {
        "before": prediction_metrics(before),
        "after": prediction_metrics(after),
        "accuracy_delta": float((a - b).mean()),
        "wrong_to_correct": int(((b == 0) & (a == 1)).sum()),
        "correct_to_wrong": int(((b == 1) & (a == 0)).sum()),
        "paired_bootstrap_95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "scope": "single training seed, held-out validation pilot; bootstrap is across examples, not training seeds",
    }


def evaluate(model, tokenizer, rows, path, cap, batch_size=4):
    existing = read_jsonl(path) if path.exists() else []
    if [r["id"] for r in existing] != [r["id"] for r in rows[: len(existing)]]:
        raise ValueError("Evaluation IDs changed")
    if len(existing) == len(rows):
        return existing
    provenance = path.parent / "preview-provenance.json"
    origin = (
        json.loads(provenance.read_text(encoding="utf-8"))["reused_examples"]
        if provenance.exists()
        else 0
    )
    if len(existing) < origin:
        raise ValueError("Truncated reused preview prefix")
    begin_at = origin + ((len(existing) - origin) // batch_size) * batch_size
    with path.open("a", encoding="utf-8") as stream, frozen(model):
        for begin in range(begin_at, len(rows), batch_size):
            batch = rows[begin : begin + batch_size]
            prompts = [prompt_tokens(tokenizer, row) for row in batch]
            width = max(map(len, prompts))
            ids = np.zeros((len(batch), width), np.int64)
            mask = np.zeros_like(ids)
            for local, prompt in enumerate(prompts):
                ids[local, -len(prompt) :] = prompt
                mask[local, -len(prompt) :] = 1
            generated = model.generate_batch(
                ids, attention_mask=mask, max_new_tokens=cap
            )
            for offset, (row, tokens) in enumerate(zip(batch, generated)):
                record = prediction_record(row, tokens, tokenizer)
                if begin + offset < len(existing):
                    if existing[begin + offset] != record:
                        raise ValueError(
                            "Resumed batch disagrees with persisted predictions"
                        )
                    continue
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                existing.append(record)
            print(
                json.dumps(
                    {
                        "stage": path.stem,
                        "n": len(existing),
                        "correct": sum(r["correct"] for r in existing),
                    }
                ),
                flush=True,
            )
    return existing
