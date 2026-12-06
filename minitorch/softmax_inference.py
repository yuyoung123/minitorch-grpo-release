"""Frozen cached-decode softmax pointwise fusion with unchanged reductions.

The owning Attention call must authorize the frozen, cached, non-prefill scope.
This helper only accepts canonical FP32 scores [B, KVH, QH/KVH, 1, K]. It returns
None for other inputs. The two CuPy reductions retain the baseline shape, dtype,
layout and order. In particular FP64 sum +0.0 precedes the FP32 cast.

Default ElementwiseKernel compiler options deliberately match CupyOps.exp's
expf compilation. Explicit RN intrinsics enforce the separate baseline FP32
arithmetic boundaries without changing libdevice options globally.
"""

from functools import lru_cache

from .cupy_ops import array_api, storage_array, tensor_array

_SHIFT_EXP = r"""
    float shifted = __fadd_rn(x, -maximum);
    y = expf(shifted);
"""
_NORMALIZE = r"""
    float partition = __double2float_rn(total);
    float reciprocal = __fdiv_rn(1.0f, partition);
    y = __fmul_rn(exponential, reciprocal);
"""


@lru_cache(maxsize=1)
def _kernels():
    cp = array_api()
    return (
        cp.ElementwiseKernel(
            "float32 x, float32 maximum",
            "float32 y",
            _SHIFT_EXP,
            "mt_frozen_decode_softmax_shift_exp",
        ),
        cp.ElementwiseKernel(
            "float32 exponential, float64 total",
            "float32 y",
            _NORMALIZE,
            "mt_frozen_decode_softmax_normalize",
        ),
    )


def softmax_frozen_decode(scores):
    """Return fresh probabilities, or None for the original softmax fallback."""
    if (
        getattr(scores.backend, "device_storage", None) != "cupy"
        or scores.requires_grad()
        or len(scores.shape) != 5
        or scores.shape[3] != 1
        or any(d <= 0 for d in scores.shape)
    ):
        return None
    expected, stride = [], 1
    for dim in reversed(scores.shape):
        expected.append(stride)
        stride *= dim
    if tuple(scores._tensor.strides) != tuple(reversed(expected)):
        return None
    cp = array_api()
    storage = scores._tensor._storage
    if (
        type(storage) is not cp.ndarray
        or storage.dtype != cp.float32
        or storage.ndim != 1
        or not storage.flags.c_contiguous
        or storage.size != stride
        or storage.device.id != cp.cuda.runtime.getDevice()
    ):
        return None
    values = storage_array(scores)
    # Exactly CupyOps.reduce(max, start=-inf), including FP32 materialization.
    maximum = cp.ascontiguousarray(
        cp.maximum(values.max(axis=4, keepdims=True), -float("inf")),
        dtype=cp.float32,
    )
    shift_exp, normalize = _kernels()
    exponentials = shift_exp(values, maximum)
    # Same contiguous FP32 input, FP64 reduction and +0.0 as CupyOps.reduce(add).
    total = cp.sum(exponentials, axis=4, keepdims=True, dtype=cp.float64)
    total = total + 0.0
    return tensor_array(normalize(exponentials, total), scores.backend)
