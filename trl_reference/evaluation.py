"""Identical greedy validation protocol before and after training."""

from pathlib import Path

from evaluation.artifacts import file_hash, read_jsonl, write_json, write_jsonl
from evaluation.gsm8k_protocol import SYSTEM_PROMPT, parse_answer


def reuse_baseline(source, output, validation, config):
    """Reuse a full base-model evaluation only after checking its contracts."""
    import json
    import shutil
    from dataclasses import asdict

    source, output = Path(source), Path(output)
    expected = asdict(config)
    previous = json.loads((source / "config.json").read_text())
    source_seed = previous.pop("seed")
    target_seed = expected.pop("seed")
    if previous != expected:
        raise ValueError("Baseline configuration differs")
    for name in ("data_manifest.json", "protocol.json", "selected_ids.json"):
        if json.loads((source / name).read_text()) != json.loads(
            (output / name).read_text()
        ):
            raise ValueError(f"Baseline contract differs: {name}")
    a = json.loads((source / "local_model_snapshot.json").read_text())
    b = json.loads((output / "local_model_snapshot.json").read_text())
    if a["sha256"] != b["sha256"] or a["expected_revision"] != b["expected_revision"]:
        raise ValueError("Baseline model snapshot differs")
    rows = read_jsonl(source / "baseline_predictions.jsonl")
    if (
        not rows
        or len(rows) != len(validation)
        or len({r["id"] for r in rows}) != len(rows)
    ):
        raise ValueError("Baseline is incomplete or contains duplicate IDs")
    for record, example in zip(rows, validation):
        prediction = parse_answer(record["completion"])
        gold = parse_answer(example["answer"])
        if (
            record["id"] != example["id"]
            or record["gold"] != str(gold)
            or record["valid"] != (prediction is not None)
            or record["correct"] != (prediction is not None and prediction == gold)
        ):
            raise ValueError("Baseline IDs, gold answers or strict scores differ")
    metrics = json.loads((source / "baseline_metrics.json").read_text())
    if (
        metrics["n"] != len(rows)
        or metrics["max_completion_length"] != config.max_completion_length
        or metrics["decoding"] != "greedy"
        or metrics["accuracy"] != sum(r["correct"] for r in rows) / len(rows)
        or metrics["validity"] != sum(r["valid"] for r in rows) / len(rows)
    ):
        raise ValueError("Baseline summary differs from its predictions")
    names = ("baseline_predictions.jsonl", "baseline_metrics.json")
    for name in names:
        shutil.copyfile(source / name, output / name)
    write_json(
        output / "baseline_reuse.json",
        {
            "source": str(source.resolve()),
            "contracts_verified": True,
            "sha256": {name: file_hash(source / name) for name in names},
            "source_training_seed": source_seed,
            "target_training_seed": target_seed,
            "note": "Base adapter disabled; identical model bytes and evaluation configuration, data, prompt, greedy evaluation and complete IDs/scores; training seed may differ.",
        },
    )
    return metrics


def paired_comparison(output, seed=42):
    """Paired validation changes and a descriptive bootstrap interval."""
    import numpy as np

    output = Path(output)
    before = read_jsonl(output / "baseline_predictions.jsonl")
    after = read_jsonl(output / "trained_predictions.jsonl")
    if not before or len(before) != len(after):
        raise ValueError(
            "Paired evaluation requires equally sized, nonempty prediction sets"
        )
    if len({r["id"] for r in before}) != len(before):
        raise ValueError("Duplicate validation IDs")
    if any((a["id"], a["gold"]) != (b["id"], b["gold"]) for a, b in zip(before, after)):
        raise ValueError("Paired evaluation IDs/gold answers differ")
    delta = np.array(
        [int(b["correct"]) - int(a["correct"]) for a, b in zip(before, after)]
    )
    rng = np.random.default_rng(seed)
    means = np.array(
        [rng.choice(delta, size=len(delta), replace=True).mean() for _ in range(2000)]
    )
    result = {
        "n": len(before),
        "wrong_to_correct": int((delta == 1).sum()),
        "correct_to_wrong": int((delta == -1).sum()),
        "both_correct": sum(
            a["correct"] and b["correct"] for a, b in zip(before, after)
        ),
        "both_wrong": sum(
            not a["correct"] and not b["correct"] for a, b in zip(before, after)
        ),
        "accuracy_delta": float(delta.mean()),
        "accuracy_delta_bootstrap_95_percent": np.quantile(
            means, [0.025, 0.975]
        ).tolist(),
        "bootstrap_replicates": 2000,
        "bootstrap_seed": seed,
        "note": "Paired resampling of validation examples; does not measure training-seed variability. "
        "A small sample, especially with no discordant pairs, can give a misleadingly narrow interval.",
    }
    write_json(output / "paired_comparison.json", result)
    return result


def restore_adapter_exact(model, adapter):
    """Load into an existing FP32 adapter to avoid PEFT 0.18 FP16 allocation rounding."""
    import torch
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    expected = load_peft_weights(str(adapter), device="cpu")
    loaded = model.load_adapter(
        str(adapter), adapter_name="default", is_trainable=False
    )
    if loaded.missing_keys or loaded.unexpected_keys:
        raise AssertionError(f"Adapter reload key mismatch: {loaded}")
    actual = get_peft_model_state_dict(model)
    if expected.keys() != actual.keys():
        raise AssertionError("Adapter tensor keys differ")
    for key, value in expected.items():
        torch.testing.assert_close(value, actual[key].detach().cpu(), rtol=0, atol=0)
    model.set_adapter("default")


def evaluate_saved_run(source, output, data="data/gsm8k", eval_limit=256, adapter=None):
    """Evaluate an existing run without training or modifying its artifacts."""
    import json
    from contextlib import nullcontext
    from dataclasses import asdict, replace

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    from .config import load_config
    from .contract import reference_source_hashes
    from .data import load_prepared
    from .run import environment, reset_generation_defaults, resolved_precision

    source, output = Path(source).resolve(), Path(output).resolve()
    adapter = Path(adapter).resolve() if adapter else source / "adapter"
    if not (adapter / "adapter_config.json").is_file():
        raise ValueError(f"Local adapter not found: {adapter}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Use a fresh evaluation output directory: {output}")
    config = replace(
        load_config(source / "config.json"), eval_limit=eval_limit
    ).validate()
    protocol = json.loads((source / "protocol.json").read_text())
    if protocol != {
        "system_prompt": SYSTEM_PROMPT,
        "enable_thinking": False,
        "answer_parser": "strict-final-hash-number-v1",
    }:
        raise ValueError("Source run prompt/parser protocol differs from current code")
    manifest = json.loads((source / "data_manifest.json").read_text())
    if manifest != json.loads((Path(data) / "manifest.json").read_text()):
        raise ValueError("Source run and evaluation data manifests differ")
    precision = resolved_precision(config)
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Evaluate this CUDA run on an allocated GPU node")
    if config.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    set_seed(config.seed)
    if config.device == "cuda" and precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    # Preserve the source run's resolved precision if auto would change on a new GPU.
    contract_path = source / "runtime_contract.json"
    if contract_path.exists():
        recorded = json.loads(contract_path.read_text())["precision"]
        original = (
            "fp16" if recorded["fp16"] else "bf16" if recorded["bf16"] else "fp32"
        )
        if precision != original:
            raise ValueError(
                f"Source precision was {original}, current hardware resolves {precision}; "
                "use matching hardware for this evaluation"
            )
    snapshot = snapshot_download(
        config.model,
        revision=manifest["model_revision"],
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
    )
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    _, validation, _ = load_prepared(config, data, tokenizer)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
        precision
    ]
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        dtype=dtype,
        attn_implementation=config.attention_implementation,
    )
    reset_generation_defaults(model)
    model = get_peft_model(model, PeftConfig.from_pretrained(str(adapter)))
    restore_adapter_exact(model, adapter)
    model.to(config.device)
    model.requires_grad_(False)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", asdict(config))
    write_json(output / "environment.json", environment())
    write_json(output / "data_manifest.json", manifest)
    write_json(output / "selected_ids.json", {"validation": list(validation["id"])})
    write_json(
        output / "evaluation_source.json",
        {
            "source_run": str(source),
            "adapter": str(adapter),
            "resolved_precision": precision,
            "adapter_roundtrip_verified": True,
            "source_config": json.loads((source / "config.json").read_text()),
            "adapter_sha256": {
                p.name: file_hash(p) for p in adapter.glob("adapter_model.*")
            },
            "source_sha256": reference_source_hashes(),
        },
    )
    autocast = (
        torch.autocast("cuda", dtype=dtype)
        if config.device == "cuda" and precision != "fp32"
        else nullcontext()
    )
    with autocast:
        print(f"Evaluating M0 on {len(validation)} validation examples", flush=True)
        with model.disable_adapter():
            before = evaluate(model, tokenizer, validation, config, output, "baseline")
        print("Evaluating saved adapter", flush=True)
        after = evaluate(model, tokenizer, validation, config, output, "trained")
    result = {
        "evaluation_completed": True,
        "baseline": before,
        "trained": after,
        "paired": paired_comparison(output, config.seed),
    }
    write_json(output / "evaluation_summary.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def evaluate(model, tokenizer, dataset, config, output, label):
    import torch

    was_training = model.training
    old_cache = model.config.use_cache
    checkpointing = model.is_gradient_checkpointing
    if checkpointing:
        model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True
    rows = []
    try:
        with torch.inference_mode():
            for index, row in enumerate(dataset, 1):
                inputs = tokenizer(
                    row["prompt"], return_tensors="pt", add_special_tokens=False
                ).to(model.device)
                generated = model.generate(
                    **inputs,
                    max_new_tokens=config.max_completion_length,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )[0, inputs["input_ids"].shape[1] :]
                text = tokenizer.decode(generated, skip_special_tokens=True)
                prediction = parse_answer(text)
                rows.append(
                    {
                        "id": row["id"],
                        "completion": text,
                        "prediction": None if prediction is None else str(prediction),
                        "gold": str(parse_answer(row["answer"])),
                        "correct": prediction is not None
                        and prediction == parse_answer(row["answer"]),
                        "valid": prediction is not None,
                        "tokens": len(generated),
                        "truncated": int(generated[-1]) != tokenizer.eos_token_id,
                    }
                )
                if index % 32 == 0 or index == len(dataset):
                    print(f"[{label}] evaluated {index}/{len(dataset)}", flush=True)
    finally:
        model.config.use_cache = old_cache
        if checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        model.train(was_training)
    metrics = {
        "label": label,
        "split": "validation_from_train",
        "n": len(rows),
        "accuracy": sum(r["correct"] for r in rows) / len(rows),
        "mean_reward": sum(r["correct"] for r in rows) / len(rows),
        "validity": sum(r["valid"] for r in rows) / len(rows),
        "truncation_rate": sum(r["truncated"] for r in rows) / len(rows),
        "mean_completion_tokens": sum(r["tokens"] for r in rows) / len(rows),
        "decoding": "greedy",
        "max_completion_length": config.max_completion_length,
    }
    write_jsonl(Path(output) / f"{label}_predictions.jsonl", rows)
    write_json(Path(output) / f"{label}_metrics.json", metrics)
    return metrics
