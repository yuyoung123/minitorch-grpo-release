"""Temporary model-state changes shared by inference and recomputation."""

from contextlib import contextmanager
from contextvars import ContextVar

_FROZEN_INFERENCE_MODULES = ContextVar(
    "minitorch_frozen_inference_modules", default=frozenset()
)


def is_frozen_inference(module):
    """Whether this exact module belongs to an active frozen(model) scope.

    A frozen input alone is insufficient: the first layer of a training forward
    can have frozen inputs and base weights before reaching trainable LoRA.
    This marker changes no math, gradient flags, or Module.training behavior.
    """
    return id(module) in _FROZEN_INFERENCE_MODULES.get()


def _module_ids(model):
    pending, found = [model], set()
    while pending:
        current = pending.pop()
        if id(current) in found:
            continue
        found.add(id(current))
        pending.extend(current.modules())
    return frozenset(found)


@contextmanager
def frozen(model, disable_adapter=False):
    flags = [(p, p.value.requires_grad()) for p in model.parameters()]
    layers = []
    scope_token = None

    def walk(m):
        from minitorch.lora import LoRALinear

        if isinstance(m, LoRALinear):
            layers.append((m, m.scaling))
            m.scaling = 0.0
        for child in m._modules.values():
            walk(child)

    try:
        for p, _ in flags:
            p.value.requires_grad_(False)
        if disable_adapter:
            walk(model)
        scope_token = _FROZEN_INFERENCE_MODULES.set(
            _FROZEN_INFERENCE_MODULES.get() | _module_ids(model)
        )
        yield
    finally:
        if scope_token is not None:
            _FROZEN_INFERENCE_MODULES.reset(scope_token)
        for m, scale in layers:
            m.scaling = scale
        for p, flag in flags:
            p.value.requires_grad_(flag)
