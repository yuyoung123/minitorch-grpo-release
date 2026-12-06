"""Qwen3 building blocks, composed from MiniTorch operators and autograd.

Reference semantics: Transformers 4.57.3 Qwen3 (Apache-2.0).
No PyTorch calls are used for model computation.
"""

import math
from functools import lru_cache

import numpy as np

from .cupy_ops import array_api, storage_array, tensor_array
from .indexing import embedding_lookup, index_select
from .model_state import is_frozen_inference
from .module import Module, Parameter
from .nn import silu, softmax
from .rmsnorm_inference import rmsnorm_inference
from .rope_inference import rope_frozen_decode
from .softmax_inference import softmax_frozen_decode
from .tensor_functions import Function, tensor_from_numpy


def parameter(shape, backend, initialize=True, fill=None):
    """Allocate a parameter, or leave storage for the strict checkpoint loader."""
    if not initialize:
        values = np.empty(shape, dtype=np.float32)
    elif fill is not None:
        values = np.full(shape, fill, dtype=np.float32)
    else:
        values = np.random.normal(0, 0.02, shape).astype(np.float32)
    return Parameter(tensor_from_numpy(values, backend=backend))


class Qwen3Linear(Module):
    """MiniTorch layout (in, out); checkpoint loading transposes HF weights."""

    def __init__(self, in_features, out_features, backend, bias=False, initialize=True):
        super().__init__()
        self.weight = parameter((in_features, out_features), backend, initialize)
        self.bias = (
            parameter((out_features,), backend, initialize, fill=0) if bias else None
        )

    def forward(self, x):
        shape = x.shape[:-1]
        output = x.contiguous().view(math.prod(shape), x.shape[-1]) @ self.weight.value
        if self.bias is not None:
            output = output + self.bias.value
        return output.view(*shape, self.weight.value.shape[1])


class Qwen3Embedding(Module):
    def __init__(self, vocab_size, hidden_size, backend, initialize=True):
        super().__init__()
        self.weight = parameter((vocab_size, hidden_size), backend, initialize)

    def forward(self, ids):
        return embedding_lookup(self.weight.value, ids)


class Qwen3RMSNorm(Module):
    def __init__(self, size, eps, backend, initialize=True):
        super().__init__()
        self.weight = parameter((size,), backend, initialize, fill=1)
        self.eps = eps

    def forward(self, x):
        weight = self.weight.value
        if (
            is_frozen_inference(self)
            and getattr(x.backend, "device_storage", None) == "cupy"
            and x.backend is weight.backend
            and len(x.shape) >= 1
            and x.shape[-1] > 0
            and weight.shape == (x.shape[-1],)
            and not x.requires_grad()
            and not weight.requires_grad()
        ):
            return rmsnorm_inference(x, weight, self.eps)
        return (
            x * ((x * x).mean(len(x.shape) - 1) + self.eps) ** -0.5 * self.weight.value
        )


class RotateHalf(Function):
    """RoPE permutation without device-to-host index validation at every layer."""

    @staticmethod
    def forward(ctx, x):
        xp = array_api()
        values = storage_array(x)
        half = x.shape[-1] // 2
        if x.shape[-1] % 2:
            raise ValueError("RoPE requires an even head dimension")
        return tensor_array(
            xp.concatenate([-values[..., half:], values[..., :half]], axis=-1),
            x.backend,
        )

    @staticmethod
    def backward(ctx, grad):
        xp = array_api()
        values = storage_array(grad)
        half = grad.shape[-1] // 2
        return tensor_array(
            xp.concatenate([values[..., half:], -values[..., :half]], axis=-1),
            grad.backend,
        )


@lru_cache(maxsize=16)
def _rotary_tables(backend, device, dim, theta, shape, position_bytes):
    # Constants can be shared by every layer; device participates in the key.
    positions = np.frombuffer(position_bytes, dtype=np.float32).reshape(shape)
    inv_freq = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    angles = positions[..., None] * inv_freq
    angles = np.concatenate([angles, angles], axis=-1)[:, None, :, :]
    return (
        tensor_from_numpy(np.cos(angles), backend=backend),
        tensor_from_numpy(np.sin(angles), backend=backend),
    )


class Qwen3RotaryEmbedding:
    """Default, unscaled RoPE. Trigonometry only constructs constant tables."""

    def __init__(self, head_dim, theta, backend):
        self.dim, self.backend = head_dim, backend
        self.theta = theta
        self.inv_freq = 1.0 / (
            theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
        )

    def __call__(self, x, positions, *, _frozen_decode=False):
        positions = np.asarray(positions, dtype=np.float32)
        cos, sin = _rotary_tables(
            self.backend,
            array_api().cuda.runtime.getDevice(),
            self.dim,
            self.theta,
            positions.shape,
            positions.tobytes(),
        )
        if _frozen_decode:
            output = rope_frozen_decode(x, cos, sin, self.dim)
            if output is not None:
                return output
        return x * cos + RotateHalf.apply(x) * sin


class Qwen3Attention(Module):
    def __init__(self, config, backend, initialize=True):
        super().__init__()
        self.heads, self.kv_heads, self.dim = (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )
        for name, output in [
            ("q_proj", self.heads * self.dim),
            ("k_proj", self.kv_heads * self.dim),
            ("v_proj", self.kv_heads * self.dim),
        ]:
            setattr(
                self,
                name,
                Qwen3Linear(
                    config.hidden_size,
                    output,
                    backend,
                    config.attention_bias,
                    initialize,
                ),
            )
        self.o_proj = Qwen3Linear(
            self.heads * self.dim,
            config.hidden_size,
            backend,
            config.attention_bias,
            initialize,
        )
        self.q_norm = Qwen3RMSNorm(self.dim, config.rms_norm_eps, backend, initialize)
        self.k_norm = Qwen3RMSNorm(self.dim, config.rms_norm_eps, backend, initialize)
        self.rotary = Qwen3RotaryEmbedding(self.dim, config.rope_theta, backend)

    def forward(self, x, mask, positions, past=None, use_cache=False):
        if past is not None and not use_cache:
            raise ValueError("past requires use_cache=True")
        if (use_cache or past is not None) and (
            x.requires_grad() or any(p.value.requires_grad() for p in self.parameters())
        ):
            raise ValueError(
                "Cached attention is inference-only; freeze parameters and inputs"
            )
        batch, length, _ = x.shape
        q = self.q_norm(
            self.q_proj(x).view(batch, length, self.heads, self.dim)
        ).permute(0, 2, 1, 3)
        k = self.k_norm(
            self.k_proj(x).view(batch, length, self.kv_heads, self.dim)
        ).permute(0, 2, 1, 3)
        v = (
            self.v_proj(x)
            .view(batch, length, self.kv_heads, self.dim)
            .permute(0, 2, 1, 3)
        )
        if (
            is_frozen_inference(self)
            and use_cache
            and past is not None
            and length == 1
            and not x.requires_grad()
        ):
            q = self.rotary(q, positions, _frozen_decode=True)
            k = self.rotary(k, positions, _frozen_decode=True)
        else:
            q, k = self.rotary(q, positions), self.rotary(k, positions)
        if past is not None:
            xp = array_api()
            k = tensor_array(
                xp.concatenate([storage_array(past[0]), storage_array(k)], axis=2),
                x.backend,
            )
            v = tensor_array(
                xp.concatenate([storage_array(past[1]), storage_array(v)], axis=2),
                x.backend,
            )
        present = (k, v) if use_cache else None
        kv_length = k.shape[2]
        repeats = self.heads // self.kv_heads
        if use_cache:
            # Treat the Q-head group as extra query rows, rather than copying
            # the entire cached K/V twice for grouped-query attention.
            q = q.contiguous().view(batch * self.kv_heads, repeats * length, self.dim)
            k = (
                k.contiguous()
                .view(batch * self.kv_heads, kv_length, self.dim)
                .permute(0, 2, 1)
            )
            v = v.contiguous().view(batch * self.kv_heads, kv_length, self.dim)
            scores = (q @ k).view(
                batch, self.kv_heads, repeats, length, kv_length
            ) * self.dim**-0.5
            scores = scores + mask.contiguous().view(batch, 1, 1, length, kv_length)
            probabilities = None
            if is_frozen_inference(self) and past is not None and length == 1:
                probabilities = softmax_frozen_decode(scores)
            if probabilities is None:
                probabilities = softmax(scores, 4)
            probabilities = probabilities.contiguous().view(
                batch * self.kv_heads, repeats * length, kv_length
            )
            output = (probabilities @ v).view(batch, self.heads, length, self.dim)
            result = self.o_proj(
                output.permute(0, 2, 1, 3)
                .contiguous()
                .view(batch, length, self.heads * self.dim)
            )
            return result, present
        if repeats != 1:
            # Repeat KV heads in HF's [kv0, kv0, kv1, kv1, ...] order.
            ids = tensor_from_numpy(
                np.repeat(np.arange(self.kv_heads), repeats), backend=x.backend
            )
            k, v = index_select(k, ids, 1), index_select(v, ids, 1)
        q = q.contiguous().view(batch * self.heads, length, self.dim)
        k = (
            k.contiguous()
            .view(batch * self.heads, kv_length, self.dim)
            .permute(0, 2, 1)
        )
        v = v.contiguous().view(batch * self.heads, kv_length, self.dim)
        scores = (q @ k).view(
            batch, self.heads, length, kv_length
        ) * self.dim**-0.5 + mask
        probabilities = (
            softmax(scores, 3).contiguous().view(batch * self.heads, length, kv_length)
        )
        output = (probabilities @ v).view(batch, self.heads, length, self.dim)
        result = self.o_proj(
            output.permute(0, 2, 1, 3)
            .contiguous()
            .view(batch, length, self.heads * self.dim)
        )
        return result


class Qwen3MLP(Module):
    def __init__(self, config, backend, initialize=True):
        super().__init__()
        self.gate_proj = Qwen3Linear(
            config.hidden_size, config.intermediate_size, backend, initialize=initialize
        )
        self.up_proj = Qwen3Linear(
            config.hidden_size, config.intermediate_size, backend, initialize=initialize
        )
        self.down_proj = Qwen3Linear(
            config.intermediate_size, config.hidden_size, backend, initialize=initialize
        )

    def forward(self, x):
        return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(Module):
    def __init__(self, config, backend, initialize=True):
        super().__init__()
        self.self_attn = Qwen3Attention(config, backend, initialize)
        self.mlp = Qwen3MLP(config, backend, initialize)
        self.input_layernorm = Qwen3RMSNorm(
            config.hidden_size, config.rms_norm_eps, backend, initialize
        )
        self.post_attention_layernorm = Qwen3RMSNorm(
            config.hidden_size, config.rms_norm_eps, backend, initialize
        )

    def forward(self, x, mask, positions, past=None, use_cache=False):
        attention = self.self_attn(
            self.input_layernorm(x), mask, positions, past, use_cache
        )
        if use_cache:
            attention, present = attention
        x = x + attention
        result = x + self.mlp(self.post_attention_layernorm(x))
        return (result, present) if use_cache else result
