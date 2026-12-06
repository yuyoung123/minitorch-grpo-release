"""Layer recomputation for MiniTorch autograd; no PyTorch graph is involved."""

from .model_state import frozen
from .tensor_functions import Function


def checkpoint_layer(layer, x, mask, positions):
    parameters = [p for p in layer.parameters() if p.value.requires_grad()]

    class LayerCheckpoint(Function):
        @staticmethod
        def forward(ctx, raw_x, *weights):
            ctx.save_for_backward(raw_x, weights)
            with frozen(layer):
                return layer(raw_x, mask, positions)

        @staticmethod
        def backward(ctx, upstream):
            raw_x, weights = ctx.saved_values
            local_x = raw_x.detach()
            local_x.requires_grad_(ctx.input_needs_grad[0])
            original = [p.value for p in parameters]
            try:
                for p, value in zip(parameters, weights):
                    p.value = value.detach()
                    p.value.requires_grad_(True)
                output = layer(local_x, mask, positions)
                output.backward(upstream)
                gradients = tuple(p.value.grad.detach() for p in parameters)
                return (
                    local_x.grad.detach() if local_x.grad is not None else 0.0,
                    *gradients,
                )
            finally:
                for p, value in zip(parameters, original):
                    p.value = value

    return LayerCheckpoint.apply(x, *(p.value for p in parameters))
