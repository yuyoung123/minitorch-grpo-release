"""Resolved runtime metadata for a future MiniTorch implementation.

This is a settings/shape manifest, not a numerical parity fixture. It deliberately
does not export model tensors, initial adapter weights, or sampled token batches.
"""

import hashlib
import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path

from evaluation.artifacts import file_hash


def _json_default(value):
    import torch

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, (Path, torch.dtype, torch.device)):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f"Unsupported runtime metadata type: {type(value).__name__}")


def reference_source_hashes():
    root = Path(__file__).resolve().parents[1]
    source_paths = [
        *sorted(Path(__file__).resolve().parent.glob("*.py")),
        root / "evaluation/artifacts.py",
        root / "evaluation/gsm8k_protocol.py",
    ]
    return {path.relative_to(root).as_posix(): file_hash(path) for path in source_paths}


def runtime_contract(config, trainer, tokenizer):
    """Return JSON-safe resolved settings without changing or running the model.

    Generation resolution intentionally uses the pinned Transformers helper:
    serializing TRL's requested config alone misses model-default fallbacks.
    Optimizer creation is deferred by Trainer; report that fact rather than
    creating an optimizer merely to inspect it.
    """
    import torch

    model = trainer.model
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    resolved_generation, _ = base_model._prepare_generation_config(
        trainer.generation_config, None, disable_compile=True
    )
    dtype_counts = {"base": {}, "adapter": {}}
    trainable = {}
    for name, parameter in model.named_parameters():
        category = "adapter" if ".lora_" in name else "base"
        dtype = str(parameter.dtype)
        counts = dtype_counts[category]
        counts[dtype] = counts.get(dtype, 0) + parameter.numel()
        if parameter.requires_grad:
            trainable[name] = {"shape": list(parameter.shape), "dtype": dtype}

    lora_modules = {}
    for name, module in model.named_modules():
        if not hasattr(module, "lora_A") or not hasattr(module, "lora_B"):
            continue
        adapters = {}
        for adapter, layer_a in module.lora_A.items():
            layer_b = module.lora_B[adapter]
            adapters[adapter] = {
                "A_shape": list(layer_a.weight.shape),
                "B_shape": list(layer_b.weight.shape),
                "A_dtype": str(layer_a.weight.dtype),
                "B_dtype": str(layer_b.weight.dtype),
                "rank": module.r[adapter],
                "alpha": module.lora_alpha[adapter],
                "scaling": module.scaling[adapter],
                "dropout": getattr(module.lora_dropout[adapter], "p", 0.0),
            }
        lora_modules[name] = {
            "base_weight_shape": list(module.get_base_layer().weight.shape),
            "fan_in_fan_out": module.fan_in_fan_out,
            "merged_adapters": list(module.merged_adapters),
            "adapters": adapters,
        }

    chat_template = tokenizer.chat_template
    template_bytes = (
        chat_template.encode("utf-8")
        if isinstance(chat_template, str)
        else json.dumps(chat_template, sort_keys=True, ensure_ascii=False).encode(
            "utf-8"
        )
    )
    tokenizer_backend = getattr(tokenizer, "backend_tokenizer", None)
    backend_hash = (
        hashlib.sha256(tokenizer_backend.to_str().encode("utf-8")).hexdigest()
        if tokenizer_backend is not None
        else None
    )
    args = trainer.args
    accelerator = trainer.accelerator
    scaler = getattr(accelerator, "scaler", None)
    optimizer = trainer.optimizer
    optimizer_keys = (
        "optim",
        "optim_args",
        "learning_rate",
        "adam_beta1",
        "adam_beta2",
        "adam_epsilon",
        "weight_decay",
        "max_grad_norm",
        "lr_scheduler_type",
        "warmup_steps",
        "gradient_accumulation_steps",
    )
    metadata = {
        "schema_version": 1,
        "parity": {
            "status": "not_verified",
            "contains_tensor_replay": False,
            "note": "Settings and shapes only; matching seeds do not establish cross-framework numerical parity.",
        },
        "model": {
            "config": base_model.config.to_dict(),
            "attention_implementation": base_model.config._attn_implementation,
            "parameter_numel_by_dtype": dtype_counts,
            "trainable_parameters": trainable,
        },
        "lora": {
            "configs": {
                name: value.to_dict()
                for name, value in getattr(model, "peft_config", {}).items()
            },
            "modules": lora_modules,
            "weight_convention": "W[out,in]; A[r,in]; B[out,r]; y=x@W.T + scaling*(x@A.T@B.T)",
        },
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "padding_side": tokenizer.padding_side,
            "truncation_side": tokenizer.truncation_side,
            "vocab_size": tokenizer.vocab_size,
            "length_including_added_tokens": len(tokenizer),
            "model_vocab_size": base_model.config.vocab_size,
            "special_token_ids": {
                key: getattr(tokenizer, key)
                for key in (
                    "bos_token_id",
                    "eos_token_id",
                    "pad_token_id",
                    "unk_token_id",
                )
            },
            "all_special_ids": tokenizer.all_special_ids,
            "chat_template_sha256": hashlib.sha256(template_bytes).hexdigest()
            if chat_template is not None
            else None,
            "backend_tokenizer_sha256": backend_hash,
            "backend_hash_format": "tokenizers JSON from backend_tokenizer.to_str(); includes the token-ID mapping",
        },
        "generation": {
            "requested": trainer.generation_config.to_dict(),
            "resolved": resolved_generation.to_dict(),
            "resolution": "Transformers _prepare_generation_config(use_model_defaults=None, disable_compile=True)",
        },
        "objective": {
            "settings": {
                key: getattr(args, key)
                for key in (
                    "loss_type",
                    "scale_rewards",
                    "importance_sampling_level",
                    "beta",
                    "epsilon",
                    "epsilon_high",
                    "delta",
                    "use_bias_correction_kl",
                    "mask_truncated_completions",
                    "num_generations",
                    "num_iterations",
                    "steps_per_generation",
                )
            },
            "pinned_trl_constants": {
                "group_std_correction": 1,
                "advantage_denominator_epsilon": 1e-4,
                "entropy_loss_coefficient": 0.0,
            },
            "reduction": "mean valid-token loss per completion, then mean completions",
            "kl_estimator": "exp(logp_ref-logp) - (logp_ref-logp) - 1",
            "reference_policy": "frozen unadapted base model with PEFT adapter disabled",
            "detached": {
                "advantages": True,
                "old_log_probabilities": True,
                "reference_log_probabilities": True,
            },
            "mask": "Prompt and padding excluded; first EOS included; truncated completions retained.",
            "note": "Constants and reduction describe the pinned TRL 0.26.0 GRPO path, not an independent parity check.",
        },
        "optimizer": {
            "settings": {key: getattr(args, key) for key in optimizer_keys},
            "created": optimizer is not None,
            "class": type(optimizer).__name__ if optimizer is not None else None,
            "defaults": dict(optimizer.defaults) if optimizer is not None else None,
        },
        "precision": {
            "requested_device": config.device,
            "requested_precision": config.precision,
            "requested_attention_implementation": config.attention_implementation,
            "fp16": args.fp16,
            "bf16": args.bf16,
            "tf32_argument": args.tf32,
            "accelerate_mixed_precision": accelerator.mixed_precision,
            "native_amp": accelerator.native_amp,
            "scaler_class": type(scaler).__name__ if scaler is not None else None,
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "note": "Parameter storage dtypes are recorded separately from forward autocast and gradient scaling.",
        },
        "source_sha256": reference_source_hashes(),
    }
    return json.loads(json.dumps(metadata, default=_json_default, allow_nan=False))
