"""Validated configuration for the supported dense Qwen3 architecture."""

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class Qwen3Config:
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 40960
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    attention_dropout: float = 0.0
    bos_token_id: int = 151643
    eos_token_id: int = 151645

    def __post_init__(self):
        for name in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError(
                "Q heads must be divisible by KV heads; head_dim must be even"
            )
        if self.attention_dropout != 0:
            raise ValueError("Only zero attention dropout is currently supported")
        for name in ("tie_word_embeddings", "attention_bias"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        for name in ("rms_norm_eps", "rope_theta"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")

    @classmethod
    def from_dict(cls, values):
        if (
            values.get("model_type", "qwen3") != "qwen3"
            or values.get("hidden_act", "silu") != "silu"
        ):
            raise ValueError("Expected a dense Qwen3 model using SiLU")
        if values.get("rope_scaling") is not None or values.get(
            "use_sliding_window", False
        ):
            raise ValueError(
                "Scaled RoPE and sliding-window attention are not implemented"
            )
        if any(kind != "full_attention" for kind in values.get("layer_types", [])):
            raise ValueError("Only full attention is supported")
        return cls(**{f.name: values[f.name] for f in fields(cls) if f.name in values})

    @classmethod
    def from_json(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
