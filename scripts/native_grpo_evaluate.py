"""Paired full-validation evaluation of a completed native GRPO checkpoint."""

import argparse
import json
import shutil
from pathlib import Path

from transformers import AutoTokenizer

from evaluation.artifacts import file_hash, read_jsonl
from evaluation.gsm8k import prediction_record
from evaluation.native_baseline import reuse_full_baseline
from evaluation.native_grpo import evaluate, paired_summary, source_hashes, write_json
from minitorch import Qwen3ForCausalLM
from minitorch.grpo_training import GRPOTrainer
from minitorch.lora import initialize_lora
from minitorch.model_state import frozen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--baseline-from",
        help="Audit and reuse complete frozen-base validation, preserving original batch protocol",
    )
    args = p.parse_args()
    run = Path(args.run)
    output = Path(args.output)
    contract = json.loads((run / "contract.json").read_text(encoding="utf-8"))
    cfg = contract["settings"]
    if not (run / "summary.json").exists():
        raise ValueError("Training and preview evaluation must finish first")
    checkpoint = run / f"checkpoint-{cfg['rollouts']:05d}.npz"
    rows = read_jsonl(cfg["validation"])[: args.limit]
    if len(rows) != args.limit or args.limit < 1 or args.batch_size < 1:
        raise ValueError("Insufficient validation examples")
    if (
        file_hash(cfg["validation"])
        != contract["data_sha256"][str(Path(cfg["validation"]))]
    ):
        raise ValueError("Validation data changed")
    if {r["id"] for r in rows} & {r["id"] for r in read_jsonl(cfg["data"])}:
        raise ValueError("Train/validation ID overlap")
    protocol = {
        "training_contract": contract,
        "checkpoint_sha256": file_hash(checkpoint),
        "validation_ids": [r["id"] for r in rows],
        "greedy": True,
        "new_sample_batch_size": args.batch_size,
        "preview_batch_size": 4,
        "completion_cap": cfg["completion_tokens"],
        "source_sha256": source_hashes(__file__, "scripts/native_grpo_train.py"),
    }
    if args.baseline_from:
        protocol["baseline_source"] = {
            "path": str(Path(args.baseline_from).resolve()),
            "predictions_sha256": file_hash(Path(args.baseline_from) / "before.jsonl"),
            "contract_sha256": file_hash(Path(args.baseline_from) / "contract.json"),
        }
    if args.resume:
        if (
            json.loads((output / "contract.json").read_text(encoding="utf-8"))
            != protocol
        ):
            raise ValueError("Evaluation resume contract changed")
        if (output / "summary.json").exists():
            print((output / "summary.json").read_text(encoding="utf-8"))
            return
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "contract.json", protocol)
    tokenizer = AutoTokenizer.from_pretrained(cfg["checkpoint"], local_files_only=True)
    # Preview records are a prefix of the fixed full split; audit before reuse.
    if not args.resume:
        for name in ("before.jsonl", "after.jsonl"):
            existing = read_jsonl(run / name)
            if len(existing) > len(rows):
                raise ValueError("Preview exceeds full evaluation")
            for example, record in zip(rows, existing):
                if (
                    prediction_record(example, record["completion_ids"], tokenizer)
                    != record
                ):
                    raise ValueError("Preview failed scoring audit")
            shutil.copyfile(run / name, output / name)
        write_json(
            output / "preview-provenance.json",
            {
                "source": str(run),
                "reused_examples": len(existing),
                "before_sha256": file_hash(run / "before.jsonl"),
                "after_sha256": file_hash(run / "after.jsonl"),
                "note": (
                    "The original after-preview prefix is retained; frozen-base reuse is separately audited in baseline-provenance.json."
                    if args.baseline_from
                    else "The original fixed32-example prefix is retained; remaining held-out examples are freshly generated."
                ),
            },
        )
    model = Qwen3ForCausalLM.from_pretrained(cfg["checkpoint"])
    initialize_lora(model, rank=cfg["rank"], alpha=cfg["alpha"], seed=cfg["seed"])
    trainer = GRPOTrainer(model)
    state = trainer.load(checkpoint)
    if state["next_rollout"] != cfg["rollouts"] or trainer.step != 2 * cfg["rollouts"]:
        raise ValueError("Incomplete training checkpoint")
    # Disabling adapters temporarily changes their scaling; capture the durable
    # identity first, while load() has already verified the frozen dense base.
    model_identity = trainer.model_identity() if args.baseline_from else None
    with frozen(model, disable_adapter=True):
        if args.baseline_from:
            reuse_full_baseline(
                args.baseline_from,
                contract,
                model_identity,
                rows,
                tokenizer,
                output,
                args.batch_size,
            )
        before = evaluate(
            model,
            tokenizer,
            rows,
            output / "before.jsonl",
            cfg["completion_tokens"],
            args.batch_size,
        )
    after = evaluate(
        model,
        tokenizer,
        rows,
        output / "after.jsonl",
        cfg["completion_tokens"],
        args.batch_size,
    )
    summary = paired_summary(before, after)
    summary.update(
        optimizer_steps=trainer.step,
        training_rollouts=cfg["rollouts"],
        scope=f"single-seed fixed{args.limit} held-out validation comparison; no test-set claim",
    )
    write_json(output / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
