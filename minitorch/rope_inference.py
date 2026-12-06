"""Single-token frozen RoPE fusion with unchanged table inputs and FP32 order.

No cache allocation/layout or table construction is changed. The raw kernel reads
TensorData strides relative to each one-dimensional storage's actual data pointer,
including a contiguous storage slice with a nonzero backing-allocation offset.
Unsupported layouts return None so the original composed path remains in charge.
"""

from functools import lru_cache

from .cupy_ops import array_api, tensor_array

_SOURCE = r"""
extern "C" __global__ void mt_frozen_decode_rope(
    const float* x, const float* cosine, const float* sine, float* output,
    long long batch, long long heads, long long dim,
    long long xs0, long long xs1, long long xs3,
    long long cbatch, long long cs0, long long cs3,
    long long sbatch, long long ss0, long long ss3) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long count = batch * heads * dim;
    if (i >= count) return;
    long long d = i % dim;
    long long h = (i / dim) % heads;
    long long b = i / (dim * heads);
    long long half = dim / 2;
    long long partner = d < half ? d + half : d - half;
    long long row = b * xs0 + h * xs1;
    float xv = x[row + d * xs3];
    float rotated = x[row + partner * xs3];
    if (d < half) rotated = -rotated;
    float cv = cosine[(cbatch == 1 ? 0 : b) * cs0 + d * cs3];
    float sv = sine[(sbatch == 1 ? 0 : b) * ss0 + d * ss3];
    float left = __fmul_rn(xv, cv);
    float right = __fmul_rn(rotated, sv);
    output[i] = __fadd_rn(left, right);
}
"""


@lru_cache(maxsize=1)
def _kernel():
    return array_api().RawKernel(
        _SOURCE, "mt_frozen_decode_rope", options=("--std=c++11", "--fmad=false")
    )


def _safe_storage(tensor, cp):
    values = tensor._tensor._storage
    if (
        not isinstance(values, cp.ndarray)
        or values.dtype != cp.float32
        or values.ndim != 1
        or not values.flags.c_contiguous
    ):
        return False
    strides = tensor._tensor.strides
    if any(s < 0 for s in strides) or any(d <= 0 for d in tensor.shape):
        return False
    last = sum((d - 1) * s for d, s in zip(tensor.shape, strides))
    return last < values.size


def rope_frozen_decode(x, cosine, sine, dim):
    """Return a fresh fused output, or None for the original-path fallback.

    The owning attention layer must separately authorize its explicit frozen,
    cached, non-prefill decode scope. This low-level helper still rejects every
    gradient operand and unsupported dtype, device, shape, or storage layout.
    """
    if (
        getattr(x.backend, "device_storage", None) != "cupy"
        or x.backend is not cosine.backend
        or x.backend is not sine.backend
        or any(t.requires_grad() for t in (x, cosine, sine))
        or len(x.shape) != 4
        or x.shape[2] != 1
        or x.shape[3] != dim
        or dim <= 0
        or dim % 2
    ):
        return None
    batch, heads, _, _ = x.shape
    if batch <= 0 or heads <= 0:
        return None
    for table in (cosine, sine):
        if (
            len(table.shape) != 4
            or table.shape[0] not in (1, batch)
            or table.shape[1:] != (1, 1, dim)
        ):
            return None
    cp = array_api()
    tensors = (x, cosine, sine)
    if not all(_safe_storage(t, cp) for t in tensors):
        return None
    device = cp.cuda.runtime.getDevice()
    if any(t._tensor._storage.device.id != device for t in tensors):
        return None
    output = cp.empty(x.shape, dtype=cp.float32)
    xs, cs, ss = (t._tensor.strides for t in tensors)
    args = [x._tensor._storage, cosine._tensor._storage, sine._tensor._storage, output]
    args += [
        cp.int64(v)
        for v in (
            batch,
            heads,
            dim,
            xs[0],
            xs[1],
            xs[3],
            cosine.shape[0],
            cs[0],
            cs[3],
            sine.shape[0],
            ss[0],
            ss[3],
        )
    ]
    count = batch * heads * dim
    _kernel()(((count + 255) // 256,), (256,), tuple(args))
    return tensor_array(output, x.backend)
