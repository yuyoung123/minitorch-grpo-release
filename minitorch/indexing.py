"""Differentiable indexing on device-resident CuPy storage.

Backward scatters repeated indices additively, on the input's device.
The legacy Numba CudaOps backend remains unsupported by these primitives.
"""

import numpy as np

from .cupy_ops import array_api, storage_array, tensor_array
from .tensor_functions import Function


def integer_indices(values, upper):
    xp = array_api() if hasattr(values, "__cuda_array_interface__") else np
    values = xp.asarray(values)
    if not np.issubdtype(values.dtype, np.number) or not xp.isfinite(values).all():
        raise ValueError("Indices must be finite integers")
    if not xp.equal(values, xp.floor(values)).all():
        raise ValueError("Indices must be integers")
    if (values < 0).any() or (values >= upper).any():
        raise ValueError(f"Index outside [0, {upper})")
    return values.astype(np.int64)


class EmbeddingLookup(Function):
    @staticmethod
    def forward(ctx, weight, indices):
        if len(weight.shape) != 2:
            raise ValueError("Embedding weight must be a matrix")
        ids = integer_indices(storage_array(indices), weight.shape[0])
        ctx.save_for_backward(weight.shape, ids)
        return tensor_array(storage_array(weight)[ids], weight.backend)

    @staticmethod
    def backward(ctx, grad):
        shape, ids = ctx.saved_values
        xp = array_api()
        result = xp.zeros(shape, dtype=np.float32)
        xp.add.at(result, ids.reshape(-1), storage_array(grad).reshape(-1, shape[1]))
        return tensor_array(result, grad.backend), 0.0


class IndexSelect(Function):
    @staticmethod
    def forward(ctx, value, indices, axis):
        dim = int(axis.item())
        if not 0 <= dim < len(value.shape):
            raise ValueError("Invalid index_select axis")
        ids = integer_indices(storage_array(indices), value.shape[dim])
        if ids.ndim != 1:
            raise ValueError("index_select indices must be one-dimensional")
        ctx.save_for_backward(value.shape, ids, dim)
        xp = array_api()
        return tensor_array(xp.take(storage_array(value), ids, axis=dim), value.backend)

    @staticmethod
    def backward(ctx, grad):
        shape, ids, dim = ctx.saved_values
        xp = array_api()
        result = xp.zeros(shape, dtype=np.float32)
        xp.add.at(
            xp.moveaxis(result, dim, 0), ids, xp.moveaxis(storage_array(grad), dim, 0)
        )
        return tensor_array(result, grad.backend), 0.0, 0.0


class GatherLast(Function):
    @staticmethod
    def forward(ctx, value, indices):
        if indices.shape != value.shape[:-1]:
            raise ValueError("gather_last indices must match all leading dimensions")
        ids = integer_indices(storage_array(indices), value.shape[-1])
        ctx.save_for_backward(value.shape, ids)
        xp = array_api()
        result = xp.take_along_axis(storage_array(value), ids[..., None], axis=-1)[
            ..., 0
        ]
        return tensor_array(result, value.backend)

    @staticmethod
    def backward(ctx, grad):
        shape, ids = ctx.saved_values
        xp = array_api()
        result = xp.zeros(shape, dtype=np.float32)
        result.reshape(-1, shape[-1])[xp.arange(ids.size), ids.reshape(-1)] = (
            storage_array(grad).reshape(-1)
        )
        return tensor_array(result, grad.backend), 0.0


def embedding_lookup(weight, indices):
    return EmbeddingLookup.apply(weight, indices)


def index_select(value, indices, dim):
    return IndexSelect.apply(value, indices, value._ensure_tensor(dim))


def gather_last(value, indices):
    return GatherLast.apply(value, indices)
