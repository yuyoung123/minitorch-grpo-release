"""CLI: prepare, train, evaluate saved adapters, and inspect environments."""

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

# Keep model downloads and plotting caches inside the project by default.
os.environ.setdefault("HF_HOME", str(Path.cwd() / ".cache/huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".cache/matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path.cwd() / ".cache"))
os.environ.setdefault("PIP_CACHE_DIR", str(Path.cwd() / ".cache/pip"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from evaluation.artifacts import file_hash, write_json

from .config import load_config


def environment():
    import torch

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("torch", "trl", "transformers", "peft", "datasets", "accelerate")
        },
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "mps_available": torch.backends.mps.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory
        if torch.cuda.is_available()
        else None,
        "cuda_architectures": torch.cuda.get_arch_list()
        if torch.cuda.is_available()
        else [],
    }


def native_bf16_available(device):
    import torch

    return device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)


def resolved_precision(config):
    config.validate()
    if config.precision == "auto":
        if config.device != "cuda":
            return "fp32"
        return "bf16" if native_bf16_available(config.device) else "fp16"
    if config.precision == "bf16" and not native_bf16_available(config.device):
        raise ValueError("bf16 requires native CUDA support; use fp16 or fp32 on V100")
    return config.precision


def lora_config(config):
    from peft import LoraConfig

    return LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        init_lora_weights=True,
        use_rslora=False,
        use_dora=False,
        fan_in_fan_out=False,
        lora_bias=False,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def training_args(config, output):
    from trl import GRPOConfig

    cuda = config.device == "cuda"
    precision = resolved_precision(config)
    return GRPOConfig(
        output_dir=str(output),
        use_cpu=config.device == "cpu",
        max_steps=config.max_steps,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.micro_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_generations=config.num_generations,
        num_iterations=config.num_iterations,
        steps_per_generation=config.gradient_accumulation_steps,
        max_completion_length=config.max_completion_length,
        loss_type="grpo",
        scale_rewards="group",
        importance_sampling_level="token",
        beta=config.beta,
        epsilon=config.epsilon,
        epsilon_high=config.epsilon,
        delta=None,
        use_bias_correction_kl=False,
        mask_truncated_completions=False,
        temperature=config.temperature,
        top_p=1.0,
        top_k=0,
        generation_kwargs={"use_cache": True},
        disable_dropout=True,
        use_vllm=False,
        use_liger_kernel=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch",
        weight_decay=0.0,
        max_grad_norm=1.0,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=config.warmup_steps,
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        tf32=False if cuda and precision == "fp32" else None,
        seed=config.seed,
        data_seed=config.seed,
        logging_steps=1,
        logging_first_step=True,
        logging_nan_inf_filter=False,
        save_steps=config.save_steps,
        save_total_limit=2,
        report_to="none",
        dataloader_pin_memory=cuda,
        remove_unused_columns=False,
    )


def reset_generation_defaults(model):
    from transformers import GenerationConfig

    # Transformers 4.57 may replace generic GenerationConfig defaults (e.g. 1.0)
    # with Qwen's checkpoint sampling defaults (0.6/0.95). Reset that fallback
    # config so the explicit TRL policy distribution remains temperature=1.
    model.generation_config = GenerationConfig.from_model_config(model.config)


def train(
    config,
    data,
    output,
    initial_native_checkpoint=None,
    model_snapshot=None,
    baseline_from=None,
):
    import torch
    from huggingface_hub import snapshot_download
    from peft import get_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    from evaluation.gsm8k_protocol import (
        SYSTEM_PROMPT,
        accuracy_reward,
        completion_text,
        parse_answer,
    )

    from .contract import runtime_contract
    from .data import load_prepared
    from .evaluation import evaluate, paired_comparison
    from .profiling import ProfiledGRPOTrainer, Recorder, RunCallback

    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("This experiment currently supports one process/device only")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Use configs/local.json for the Mac smoke test"
        )
    if config.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this execution environment; use CPU")
    precision = resolved_precision(config)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(
            f"Use a fresh output directory; refusing to overwrite {output}"
        )
    output.mkdir(parents=True, exist_ok=True)
    config.validate()
    set_seed(config.seed)
    if config.device == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    manifest = json.loads((Path(data) / "manifest.json").read_text())
    revision = manifest["model_revision"]
    # Resolve the pinned checkpoint once. Transformers 4.57.3's tokenizer
    # regex detection can call model_info even in offline mode for Hub IDs;
    # passing a local snapshot avoids that request and uses its model config.
    if model_snapshot is None:
        snapshot = snapshot_download(
            config.model,
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        )
    else:
        snapshot = str(Path(model_snapshot).resolve(strict=True))
        write_json(
            output / "local_model_snapshot.json",
            {
                "path": snapshot,
                "expected_revision": revision,
                "sha256": {
                    p.name: file_hash(p)
                    for p in sorted(Path(snapshot).iterdir())
                    if p.is_file()
                },
            },
        )
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_data, validation, manifest = load_prepared(config, data, tokenizer)
    write_json(output / "config.json", asdict(config))
    write_json(output / "data_manifest.json", manifest)
    write_json(
        output / "selected_ids.json",
        {"train": list(train_data["id"]), "validation": list(validation["id"])},
    )
    write_json(output / "environment.json", environment())
    write_json(
        output / "protocol.json",
        {
            "system_prompt": SYSTEM_PROMPT,
            "enable_thinking": False,
            "answer_parser": "strict-final-hash-number-v1",
        },
    )
    (output / "pip-freeze.txt").write_text(
        subprocess.check_output([os.sys.executable, "-m", "pip", "freeze"], text=True)
    )
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
        precision
    ]
    if config.device == "cuda" and precision == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    print(f"Loading {config.model}@{revision} on {config.device}, {dtype}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        dtype=dtype,
        attn_implementation=config.attention_implementation,
    )
    reset_generation_defaults(model)
    model.config.use_cache = False
    recorder = Recorder(
        output, config.device, config.profile, config.profile_warmup_steps
    )
    reward_calls = []

    def reward(completions, answer, trainer_state=None, **kwargs):
        values = accuracy_reward(completions, answer)
        valid = [parse_answer(completion_text(c)) is not None for c in completions]
        groups = [
            values[i : i + config.num_generations]
            for i in range(0, len(values), config.num_generations)
        ]
        row = {
            "step": trainer_state.global_step if trainer_state else 0,
            "mean_reward": sum(values) / len(values),
            "validity": sum(valid) / len(valid),
            "nonconstant_groups": sum(len(set(g)) > 1 for g in groups),
            "groups": len(groups),
        }
        reward_calls.append(row)
        with (output / "rewards.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        with (output / "rollouts.jsonl").open("a", encoding="utf-8") as f:
            for index, (completion, target, value) in enumerate(
                zip(completions, answer, values)
            ):
                f.write(
                    json.dumps(
                        {
                            "step": row["step"],
                            "id": kwargs.get("id", [None] * len(values))[index],
                            "completion": completion_text(completion),
                            "answer": target,
                            "reward": value,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return values

    args = training_args(config, output)
    write_json(output / "trainer_args.json", args.to_dict())
    trainer = ProfiledGRPOTrainer(
        model=model,
        args=args,
        train_dataset=train_data,
        processing_class=tokenizer,
        reward_funcs=reward,
        recorder=recorder,
        peft_config=lora_config(config),
        capture_failure=config.capture_failure,
        callbacks=[RunCallback(output, recorder)],
    )
    if initial_native_checkpoint is not None:
        from .native_adapter import restore_initial_adapter

        imported = restore_initial_adapter(trainer.model, initial_native_checkpoint)
        write_json(output / "initial_native_adapter.json", imported)
    write_json(
        output / "runtime_contract.json",
        {
            "capture_stage": "before_training",
            **runtime_contract(config, trainer, tokenizer),
        },
    )
    initial = {
        name: p.detach().cpu().clone()
        for name, p in trainer.model.named_parameters()
        if p.requires_grad
    }
    print("Evaluating M0 on held-out training examples", flush=True)
    if baseline_from is None:
        with trainer.model.disable_adapter():
            before = evaluate(
                trainer.model, tokenizer, validation, config, output, "baseline"
            )
    else:
        from .evaluation import reuse_baseline

        before = reuse_baseline(baseline_from, output, validation, config)
    set_seed(config.seed)
    print("Starting GRPO", flush=True)
    result = trainer.train()
    # Trainer aligns special tokens and creates the optimizer during train().
    # Refresh the metadata before loading any additional adapter for evaluation.
    write_json(
        output / "runtime_contract.json",
        {
            "capture_stage": "after_training",
            **runtime_contract(config, trainer, tokenizer),
        },
    )
    trainer.save_model(str(output / "adapter"))
    tokenizer.save_pretrained(output / "adapter")
    trainer.save_state()
    delta = max(
        (p.detach().cpu() - initial[name]).abs().max().item()
        for name, p in trainer.model.named_parameters()
        if name in initial
    )
    if not all(
        torch.isfinite(p).all().item()
        for p in trainer.model.parameters()
        if p.requires_grad
    ):
        raise FloatingPointError("Non-finite adapter weights")
    expected = {
        k: v.detach().cpu().clone()
        for k, v in get_peft_model_state_dict(trainer.model).items()
    }
    # Reload into the existing FP32 adapter. Creating a new adapter on an FP16
    # base in PEFT 0.18 first copies weights into FP16, before promoting to FP32,
    # irreversibly rounding the saved FP32 values.
    loaded = trainer.model.load_adapter(
        str(output / "adapter"), adapter_name="default", is_trainable=False
    )
    if loaded.missing_keys or loaded.unexpected_keys:
        raise AssertionError(f"Adapter reload key mismatch: {loaded}")
    restored = get_peft_model_state_dict(trainer.model, adapter_name="default")
    if expected.keys() != restored.keys():
        raise AssertionError("Saved adapter keys differ after reloading")
    for key, value in expected.items():
        torch.testing.assert_close(value, restored[key].detach().cpu(), rtol=0, atol=0)
    trainer.model.set_adapter("default")
    print("Evaluating reloaded adapter", flush=True)
    after = evaluate(trainer.model, tokenizer, validation, config, output, "trained")
    paired_comparison(output, config.seed)
    mixed_groups = sum(r["nonconstant_groups"] for r in reward_calls)
    summary = {
        "completed_steps": trainer.state.global_step,
        "train_metrics": result.metrics,
        "baseline": before,
        "trained": after,
        "adapter_max_abs_change": delta,
        "nonconstant_reward_groups": mixed_groups,
        "pipeline_completed": trainer.state.global_step == config.max_steps,
        "adapter_roundtrip_verified": True,
        "adapter_parameters_changed": delta > 0,
        "learning_signal_observed": mixed_groups > 0 and delta > 0,
        "note": "Smoke completion is not evidence of downstream improvement.",
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    from .report import report

    report(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["doctor", "prepare", "train", "report", "evaluate"]
    )
    parser.add_argument("--config", default="configs/smoke.json")
    parser.add_argument("--data", default="data/gsm8k")
    parser.add_argument("--output", default="runs/smoke")
    parser.add_argument("--run", help="Source training run for evaluate")
    parser.add_argument(
        "--adapter", help="Optional local adapter/checkpoint directory for evaluate"
    )
    parser.add_argument(
        "--initial-native-checkpoint",
        help="Copy exact step-zero MiniTorch LoRA A/B into TRL",
    )
    parser.add_argument(
        "--model-snapshot",
        help="Use existing local model files without a Hub cache download",
    )
    parser.add_argument(
        "--baseline-from",
        help="Reuse a complete baseline with identical model/data/evaluation contracts",
    )
    parser.add_argument(
        "--eval-limit", type=int, default=256, help="Validation examples for evaluate"
    )
    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps(environment(), indent=2))
    elif args.command == "prepare":
        from .data import prepare

        prepare(load_config(args.config), args.data)
    elif args.command == "report":
        from .report import report

        report(args.output)
    elif args.command == "evaluate":
        if not args.run:
            parser.error("evaluate requires --run")
        from .evaluation import evaluate_saved_run

        evaluate_saved_run(
            args.run, args.output, args.data, args.eval_limit, args.adapter
        )
    else:
        train(
            load_config(args.config),
            args.data,
            args.output,
            args.initial_native_checkpoint,
            args.model_snapshot,
            args.baseline_from,
        )


if __name__ == "__main__":
    main()
