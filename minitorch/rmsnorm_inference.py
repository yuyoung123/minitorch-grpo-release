"""Frozen-inference RMSNorm with the original reduction and FP32 boundaries.

The FP64 reduction is deliberately not fused or reassociated: CuPy executes the
same sum on the same contiguous FP32 squares as CupyOps.reduce. Only the stages
after that reduction are combined. Explicit RN intrinsics preserve every FP32
store boundary from the composed operator path; powf receives a runtime exponent
so a literal -0.5 cannot invite a different compiler special-case.

Call only from a frozen model scope with non-gradient CuPy operands. The result
owns fresh storage and never aliases input or weight.
"""

from functools import lru_cache

from .cupy_ops import array_api, storage_array, tensor_array

_POST_REDUCTION_OPERATION = r"""
    float summed = __double2float_rn(total);
    float reciprocal = __fdiv_rn(1.0f, dimension);
    float mean = __fmul_rn(summed, reciprocal);
    float shifted = __fadd_rn(mean, epsilon);
    float scale = powf(shifted, exponent);
    float scaled = __fmul_rn(x, scale);
    y = __fmul_rn(scaled, weight);
"""


@lru_cache(maxsize=1)
def _kernel_bundle():
    cp = array_api()
    square = cp.ElementwiseKernel(
        "float32 x",
        "float32 y",
        "y = __fmul_rn(x, x);",
        "mt_frozen_rmsnorm_square_exact",
    )
    post = cp.ElementwiseKernel(
        "float32 x, float64 total, float32 weight, float32 dimension, "
        "float32 epsilon, float32 exponent",
        "float32 y",
        _POST_REDUCTION_OPERATION,
        "mt_frozen_rmsnorm_post_reduction_exact",
    )
    return square, post


def rmsnorm_inference(x, weight, eps):
    cp = array_api()
    square, post = _kernel_bundle()
    values = storage_array(x)
    # These are exactly CupyOps.reduce(add, start=0.0)'s FP64 operations.
    # Keeping the +0.0 and the same reduction input layout avoids changing its
    # order, accelerator dispatch, signed-zero semantics, or accumulation type.
    squared = square(values)
    total = cp.sum(squared, axis=len(x.shape) - 1, keepdims=True, dtype=cp.float64)
    total = total + 0.0
    output = post(
        values,
        total,
        storage_array(weight),
        cp.float32(x.shape[-1]),
        cp.float32(eps),
        cp.float32(-0.5),
    )
    return tensor_array(output, x.backend)
