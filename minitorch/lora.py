"""Minimal dense FP32 LoRA for Qwen3 correctness experiments.

No dropout or adapter merging is provided. GRPO/checkpoints live in grpo_training.
Load base weights before injection. Base parameters are frozen; only A/B train.
"""

import math

import numpy as np

from .module import Module, Parameter
from .modules_qwen3 import Qwen3Linear
from .tensor_functions import tensor_from_numpy

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _adapter_arrays(base_layer, rank, alpha, a, b):
    if type(rank) is not int or rank <= 0 or not math.isfinite(alpha):
        raise ValueError("Positive rank and finite alpha required")
    n_in, n_out = base_layer.weight.value.shape
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if a.shape != (n_in, rank) or b.shape != (rank, n_out):
        raise ValueError("LoRA A/B shape mismatch")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("LoRA A/B must be finite")
    return a, b


def _selected_linears(model, targets):
    selected = {}

    def walk(module, prefix=""):
        for name, child in module._modules.items():
            path = f"{prefix}.{name}" if prefix else name
            if name in targets and isinstance(child, Qwen3Linear):
                selected[path] = (module, name, child)
            else:
                walk(child, path)

    walk(model)
    return selected


def validate_adamw_settings(lr, betas, eps, weight_decay):
    try:
        valid = (
            len(betas) == 2
            and np.isfinite([lr, *betas, eps, weight_decay]).all()
            and lr >= 0
            and eps > 0
            and weight_decay >= 0
            and all(0 <= b < 1 for b in betas)
        )
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("Invalid AdamW settings")


class LoRALinear(Module):
    def __init__(self, base_layer, rank, alpha, a, b):
        super().__init__()
        a, b = _adapter_arrays(base_layer, rank, alpha, a, b)
        self.base_layer = base_layer
        for p in base_layer.parameters():
            p.value.requires_grad_(False)
        backend = base_layer.weight.value.backend
        self.lora_A = Parameter(tensor_from_numpy(a, backend=backend))
        self.lora_B = Parameter(tensor_from_numpy(b, backend=backend))
        self.scaling = float(alpha) / rank

    def forward(self, x):
        if self.scaling == 0:
            return self.base_layer(x)
        shape = x.shape[:-1]
        flat = x.contiguous().view(math.prod(shape), x.shape[-1])
        delta = ((flat @ self.lora_A.value) @ self.lora_B.value) * self.scaling
        base = self.base_layer
        # Reuse the identical flattened input only in frozen single-token decode.
        # Training, prefill, custom linear subclasses and disabled adapters retain
        # the original path; no Tensor.contiguous aliasing semantics are changed.
        if (
            type(base) is Qwen3Linear
            and getattr(x.backend, "device_storage", None) == "cupy"
            and len(x.shape) == 3
            and x.shape[1] == 1
            and not x.requires_grad()
            and not self.lora_A.value.requires_grad()
            and not self.lora_B.value.requires_grad()
            and not base.weight.value.requires_grad()
            and (base.bias is None or not base.bias.value.requires_grad())
        ):
            projected = flat @ base.weight.value
            if base.bias is not None:
                projected = projected + base.bias.value
            projected = projected.view(*shape, base.weight.value.shape[1])
        else:
            projected = base(x)
        return projected + delta.view(*shape, self.lora_B.value.shape[1])


def inject_lora(model, rank, alpha, tensors, targets=TARGETS):
    """Inject explicitly supplied (MiniTorch-layout A, B) by full module name."""
    selected = _selected_linears(model, targets)
    if not selected or set(selected) != set(tensors):
        raise ValueError("Adapter tensors must match all selected module names")
    # Validate every input before any wrapper freezes an existing base layer.
    arrays = {
        path: _adapter_arrays(child, rank, alpha, *tensors[path])
        for path, (_, _, child) in selected.items()
    }
    wrappers = {
        path: LoRALinear(child, rank, alpha, *arrays[path])
        for path, (_, _, child) in selected.items()
    }
    model.requires_grad_(False)
    for path, (parent, name, _) in selected.items():
        setattr(parent, name, wrappers[path])
    return {name: p for name, p in model.named_parameters() if p.value.requires_grad()}


class LoRAAdamW:
    """Small detached-state AdamW matching PyTorch's bias-corrected epsilon.

    This correctness path omits clipping, AMP, fused kernels and schedulers.
    """

    def __init__(
        self, parameters, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0
    ):
        validate_adamw_settings(lr, betas, eps, weight_decay)
        self.parameters = dict(parameters)
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay
        self.states = {}

    def zero_grad(self):
        for p in self.parameters.values():
            p.value.grad = None

    def step(self):
        b1, b2 = self.betas
        for name, p in self.parameters.items():
            if p.value.grad is None:
                continue
            g = p.value.grad.detach()
            if name not in self.states:
                self.states[name] = {
                    "step": 0,
                    "exp_avg": g.zeros(),
                    "exp_avg_sq": g.zeros(),
                }
            state = self.states[name]
            state["step"] += 1
            state["exp_avg"] = (state["exp_avg"] * b1 + g * (1 - b1)).detach()
            state["exp_avg_sq"] = (state["exp_avg_sq"] * b2 + g * g * (1 - b2)).detach()
            t = state["step"]
            denominator = (state["exp_avg_sq"] / (1 - b2**t)) ** 0.5 + self.eps
            value = p.value.detach() * (1 - self.lr * self.weight_decay)
            value = value - (state["exp_avg"] / (1 - b1**t)) / denominator * self.lr
            p.update(value.detach())


def initialize_lora(model, rank=8, alpha=16, seed=42, targets=TARGETS):
    """Deterministic host initialization: A ~ U(-1/sqrt(in),1/sqrt(in)), B=0."""
    if type(rank) is not int or rank <= 0:
        raise ValueError("Positive integer rank required")
    rng = np.random.default_rng(seed)
    tensors = {}
    for path, (_, _, child) in _selected_linears(model, targets).items():
        n_in, n_out = child.weight.value.shape
        bound = 1 / math.sqrt(n_in)
        tensors[path] = (
            rng.uniform(-bound, bound, (n_in, rank)).astype(np.float32),
            np.zeros((rank, n_out), np.float32),
        )
    return inject_lora(model, rank, alpha, tensors, targets)
