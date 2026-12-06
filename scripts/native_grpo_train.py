"""Offline reproducible native GPU GRPO experiment with paired GSM8K evaluation."""

import argparse
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from evaluation.artifacts import file_hash, read_jsonl
from evaluation.gsm8k import prediction_record
from evaluation.gsm8k_protocol import SYSTEM_PROMPT, parse_answer
from evaluation.native_grpo import (
    evaluate,
    paired_summary,
    prompt_tokens,
    source_hashes,
    write_json,
)
from minitorch import Qwen3ForCausalLM
from minitorch.grpo import gsm8k_reward
from minitorch.grpo_training import GRPOTrainer
from minitorch.lora import initialize_lora


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--baseline-from",
        help="Reuse a verified frozen-base baseline with identical protocol/data/model",
    )
    p.add_argument("--data", default="data/gsm8k/train.jsonl")
    p.add_argument("--validation", default="data/gsm8k/validation.jsonl")
    p.add_argument("--output", required=True)
    p.add_argument("--rollouts", type=int, default=50)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--prompts-per-batch", type=int, default=2)
    p.add_argument("--completion-tokens", type=int, default=512)
    p.add_argument("--eval-limit", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--warmup-steps", type=int, default=25)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument(
        "--resume", help="Checkpoint inside output; exact contract is required"
    )
    args = p.parse_args()
    if (
        min(
            args.rollouts,
            args.prompts_per_batch,
            args.completion_tokens,
            args.eval_limit,
            args.save_every,
        )
        < 1
        or args.group_size < 2
        or args.warmup_steps < 0
    ):
        p.error("Invalid training settings")
    rows = read_jsonl(args.data)
    validation = read_jsonl(args.validation)[: args.eval_limit]
    if (
        len(validation) != args.eval_limit
        or len(rows) < args.prompts_per_batch
        or any(parse_answer(r["answer"]) is None for r in rows + validation)
    ):
        raise ValueError("Invalid or insufficient data")
    if {r["id"] for r in rows} & {r["id"] for r in validation}:
        raise ValueError("Train/validation overlap")
    source_hash = source_hashes(__file__)
    settings = {k: v for k, v in vars(args).items() if k not in ("resume", "output")}
    contract = {
        "settings": settings,
        "source_sha256": source_hash,
        "data_sha256": {
            str(f): file_hash(f) for f in [Path(args.data), Path(args.validation)]
        },
        "evaluation_ids": [r["id"] for r in validation],
        "precision": "fp32",
        "trl_contract": "0.26.0",
        "prompt": SYSTEM_PROMPT,
        "enable_thinking": False,
        "scheduler": "constant_with_warmup",
        "micro_batch_size": 1,
    }
    output = Path(args.output)
    if args.resume:
        if (
            json.loads((output / "contract.json").read_text(encoding="utf-8"))
            != contract
        ):
            raise ValueError("Resume contract changed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "contract.json", contract)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = Qwen3ForCausalLM.from_pretrained(args.checkpoint)
    initialize_lora(model, rank=args.rank, alpha=args.alpha, seed=args.seed)
    model.model.gradient_checkpointing = True
    trainer = GRPOTrainer(model, seed=args.seed, lr=args.lr)
    trainer.lr_schedule = lambda step: (
        args.lr * min(1.0, step / max(1, args.warmup_steps))
        if args.warmup_steps
        else args.lr
    )
    from minitorch.cupy_ops import array_api

    cp = array_api()
    if not args.resume:
        write_json(
            output / "environment.json",
            {
                "python": platform.python_version(),
                "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
                "versions": {
                    n: importlib.metadata.version(n)
                    for n in ["torch", "trl", "transformers", "cupy-cuda12x"]
                },
                "model_identity": trainer.model_identity(),
            },
        )
    if args.baseline_from and not args.resume:
        source = Path(args.baseline_from)
        old_contract = json.loads(
            (source / "contract.json").read_text(encoding="utf-8")
        )
        old_env = json.loads((source / "environment.json").read_text(encoding="utf-8"))
        for key in (
            "data_sha256",
            "evaluation_ids",
            "precision",
            "prompt",
            "enable_thinking",
        ):
            if old_contract[key] != contract[key]:
                raise ValueError("Baseline protocol differs: " + key)
        if (
            old_contract["settings"]["completion_tokens"] != args.completion_tokens
            or old_env["model_identity"] != trainer.model_identity()
        ):
            raise ValueError("Baseline model/length differs")
        records = read_jsonl(source / "before.jsonl")
        if len(records) != len(validation):
            raise ValueError("Incomplete imported baseline")
        for row, record in zip(validation, records):
            if prediction_record(row, record["completion_ids"], tokenizer) != record:
                raise ValueError("Baseline record failed independent scoring audit")
        import shutil

        shutil.copyfile(source / "before.jsonl", output / "before.jsonl")
        write_json(
            output / "baseline-provenance.json",
            {
                "source": str(source),
                "source_contract": old_contract,
                "predictions_sha256": file_hash(source / "before.jsonl"),
                "note": "Frozen base/config/scales, data and prompt/length match; every reused token sequence is independently rescored. Initial LoRA B is zero, so a different training seed does not change this baseline.",
            },
        )
    before = evaluate(
        model, tokenizer, validation, output / "before.jsonl", args.completion_tokens
    )
    cursor = 0
    if not args.resume:
        trainer.save(
            output / "checkpoint-00000.npz",
            run_state={"next_rollout": 0, "contract": contract},
        )
    if args.resume:
        state = trainer.load(args.resume)
        if state["contract"] != contract:
            raise ValueError("Checkpoint run contract differs")
        cursor = state["next_rollout"]
    order = np.random.default_rng(args.seed).permutation(len(rows))
    started = time.perf_counter()
    # Per-rollout immutable metrics avoid duplicate append records after recovery.
    for index in range(cursor, args.rollouts):
        selected = [
            rows[int(order[(index * args.prompts_per_batch + j) % len(rows)])]
            for j in range(args.prompts_per_batch)
        ]
        prompts = [prompt_tokens(tokenizer, row) for row in selected]
        trainer.reward = gsm8k_reward(
            tokenizer, [r["answer"] for r in selected], args.group_size
        )
        values = trainer.train_batch(
            prompts,
            group_size=args.group_size,
            max_new_tokens=args.completion_tokens,
            micro_batch_size=1,
        )
        record = {
            "rollout": index,
            "example_ids": [r["id"] for r in selected],
            "metrics": values,
            "timings": trainer.timings,
        }
        write_json(output / f"metrics-{index:05d}.json", record)
        write_json(output / f"rollout-{index:05d}.json", trainer.last_rollout)
        print(json.dumps(dict(stage="train", **record)), flush=True)
        if (index + 1) % args.save_every == 0 or index + 1 == args.rollouts:
            path = output / f"checkpoint-{index + 1:05d}.npz"
            trainer.save(
                path, run_state={"next_rollout": index + 1, "contract": contract}
            )
    # Exercise persisted adapter and optimizer loading before the final evaluation.
    trainer.load(output / f"checkpoint-{args.rollouts:05d}.npz")
    after = evaluate(
        model, tokenizer, validation, output / "after.jsonl", args.completion_tokens
    )
    summary = paired_summary(before, after)
    summary.update(
        optimizer_steps=trainer.step,
        rollouts=args.rollouts,
        elapsed_train_and_after_seconds=time.perf_counter() - started,
    )
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
