"""FP32 Qwen3 CausalLM in MiniTorch; eager attention and inference-only KV cache."""

from pathlib import Path

import numpy as np

from .cupy_ops import CupyOps, is_cupy
from .indexing import index_select, integer_indices
from .module import Module
from .modules_qwen3 import Qwen3DecoderLayer, Qwen3Embedding, Qwen3Linear, Qwen3RMSNorm
from .qwen3_config import Qwen3Config
from .tensor import Tensor
from .tensor_functions import tensor_from_numpy
from .tensor_ops import TensorBackend


class Qwen3Model(Module):
    def __init__(self, config, backend, initialize=True):
        super().__init__()
        self.embed_tokens = Qwen3Embedding(
            config.vocab_size, config.hidden_size, backend, initialize
        )
        self.layers = Module()
        self.layer_count = config.num_hidden_layers
        self.gradient_checkpointing = False
        for i in range(config.num_hidden_layers):
            setattr(self.layers, str(i), Qwen3DecoderLayer(config, backend, initialize))
        self.norm = Qwen3RMSNorm(
            config.hidden_size, config.rms_norm_eps, backend, initialize
        )

    def forward(
        self,
        ids,
        mask,
        positions,
        output_hidden_states=False,
        past=None,
        use_cache=False,
    ):
        x = self.embed_tokens(ids)
        states = [x] if output_hidden_states else None
        presents = []
        for i in range(self.layer_count):
            layer = getattr(self.layers, str(i))
            if (
                self.gradient_checkpointing
                and not use_cache
                and any(p.value.requires_grad() for p in layer.parameters())
            ):
                from .checkpoint import checkpoint_layer

                x = checkpoint_layer(layer, x, mask, positions)
            else:
                x = layer(x, mask, positions, past[i] if past else None, use_cache)
            if use_cache:
                x, present = x
                presents.append(present)
            if output_hidden_states and i < self.layer_count - 1:
                states.append(x)
        x = self.norm(x)
        if output_hidden_states:
            states.append(x)
        return (x, states, presents) if use_cache else (x, states)


class Qwen3ForCausalLM(Module):
    def __init__(self, config=None, backend=None, initialize=True):
        super().__init__()
        self.config = config or Qwen3Config()
        self.backend = backend or TensorBackend(CupyOps)
        if not is_cupy(self.backend):
            raise NotImplementedError("Qwen3 supports only the CupyOps GPU backend")
        self.model = Qwen3Model(self.config, self.backend, initialize)
        # Tied models use the exact same Parameter object, not a copied matrix.
        self.lm_head = (
            None
            if self.config.tie_word_embeddings
            else Qwen3Linear(
                self.config.hidden_size,
                self.config.vocab_size,
                self.backend,
                initialize=initialize,
            )
        )

    def requires_grad_(self, enabled):
        for parameter in self.parameters():
            parameter.value.requires_grad_(enabled)
        return self

    def _past_length(self, past, batch):
        if past is None:
            return 0
        if (
            not isinstance(past, (list, tuple))
            or len(past) != self.config.num_hidden_layers
        ):
            raise ValueError("Invalid number of KV cache layers")
        length = None
        for pair in past:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError("Each KV cache entry must be a key/value pair")
            for value in pair:
                if not isinstance(value, Tensor) or len(value.shape) != 4:
                    raise ValueError(
                        "KV cache entries must be four-dimensional MiniTorch tensors"
                    )
                if length is None:
                    length = value.shape[2]
                expected = (
                    batch,
                    self.config.num_key_value_heads,
                    length,
                    self.config.head_dim,
                )
                if value.shape != expected or value.backend is not self.backend:
                    raise ValueError("KV cache shape/backend mismatch")
        return length

    def forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        output_hidden_states=False,
        past_key_values=None,
        use_cache=False,
        logits_to_keep=0,
    ):
        if (use_cache or past_key_values is not None) and any(
            p.value.requires_grad() for p in self.parameters()
        ):
            raise ValueError("KV cache is inference-only; freeze all parameters first")
        if past_key_values is not None and not use_cache:
            raise ValueError("past_key_values requires use_cache=True")
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("logits_to_keep must be a nonnegative integer")
        raw = (
            input_ids.to_numpy()
            if hasattr(input_ids, "to_numpy")
            else np.asarray(input_ids)
        )
        ids = integer_indices(raw, self.config.vocab_size)
        if ids.ndim != 2 or not ids.size:
            raise ValueError("input_ids must be a nonempty (batch, sequence) matrix")
        batch, length = ids.shape
        past_length = self._past_length(past_key_values, batch)
        total_length = past_length + length
        if total_length > self.config.max_position_embeddings:
            raise ValueError("Sequence exceeds configured context length")
        valid = (
            np.ones((batch, total_length), dtype=np.int64)
            if attention_mask is None
            else np.asarray(
                attention_mask.to_numpy()
                if hasattr(attention_mask, "to_numpy")
                else attention_mask
            )
        )
        if (
            valid.shape != (batch, total_length)
            or not np.isin(valid, [0, 1]).all()
            or not valid.any(axis=1).all()
        ):
            raise ValueError(
                "attention_mask must be binary, match input_ids and contain valid tokens"
            )
        # HF direct forward defaults to absolute arange; generation supplies
        # padding-aware positions explicitly.
        positions = (
            np.broadcast_to(np.arange(past_length, total_length), (batch, length))
            if position_ids is None
            else np.asarray(
                position_ids.to_numpy()
                if hasattr(position_ids, "to_numpy")
                else position_ids
            )
        )
        if positions.shape not in ((1, length), (batch, length)):
            raise ValueError(
                "position_ids must have shape (1, sequence) or (batch, sequence)"
            )
        positions = integer_indices(positions, self.config.max_position_embeddings)
        allowed = (
            np.arange(total_length)[None, :]
            <= np.arange(past_length, total_length)[:, None]
        )[None, None, :, :]
        allowed = allowed & valid[:, None, None, :].astype(bool)
        mask = tensor_from_numpy(
            np.where(allowed, 0.0, np.finfo(np.float32).min).astype(np.float32),
            backend=self.backend,
        )
        token_tensor = tensor_from_numpy(ids, backend=self.backend)
        result = self.model(
            token_tensor,
            mask,
            positions,
            output_hidden_states,
            past_key_values,
            use_cache,
        )
        hidden, states = result[:2]
        if logits_to_keep and logits_to_keep < length:
            hidden = index_select(
                hidden,
                tensor_from_numpy(
                    np.arange(length - logits_to_keep, length), backend=self.backend
                ),
                1,
            )
            length = logits_to_keep
        if self.lm_head is None:
            logits = hidden.contiguous().view(
                batch * length, self.config.hidden_size
            ) @ self.model.embed_tokens.weight.value.permute(1, 0)
            logits = logits.view(batch, length, self.config.vocab_size)
        else:
            logits = self.lm_head(hidden)
        if use_cache:
            return (
                (logits, states, result[2])
                if output_hidden_states
                else (logits, result[2])
            )
        return (logits, states) if output_hidden_states else logits

    def generate_batch(
        self,
        input_ids,
        attention_mask=None,
        max_new_tokens=512,
        eos_token_id=None,
        progress=None,
    ):
        """Optional frozen-model cached decoding. See qwen3_generation."""
        from .qwen3_generation import generate_batch

        return generate_batch(
            self, input_ids, attention_mask, max_new_tokens, eos_token_id, progress
        )

    def generate(
        self, input_ids, max_new_tokens=16, eos_token_id=None, attention_mask=None
    ):
        """Uncached single-prompt greedy decoding. See qwen3_generation."""
        from .qwen3_generation import generate

        return generate(self, input_ids, max_new_tokens, eos_token_id, attention_mask)

    @classmethod
    def from_pretrained(cls, directory, backend=None, trainable=False):
        from .qwen3_weights import load_weights

        model = cls(
            Qwen3Config.from_json(Path(directory) / "config.json"),
            backend,
            initialize=False,
        )
        model.requires_grad_(trainable)
        model.weight_report = load_weights(model, directory)
        model.eval()
        return model
