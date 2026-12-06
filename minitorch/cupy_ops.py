"""Device-resident CUDA primitives; MiniTorch still owns the autograd graph.

CuPy is imported lazily. Qwen3 requires this backend. Matmul uses
cuBLAS; elementwise kernels preserve the existing MiniTorch scalar semantics.
"""

import os
import sys
from pathlib import Path

from .tensor_ops import TensorOps

_dll_directories = []
_configured = False


def array_api():
    global _configured
    if not _configured and sys.platform == "win32":
        # Optional NVIDIA pip wheels make a local toolkit installation unnecessary.
        # Keep handles alive: closing them removes the DLL search directories.
        for root in sys.path:
            nvidia = Path(root) / "nvidia"
            if nvidia.is_dir():
                for binary_dir in nvidia.glob("*/bin"):
                    _dll_directories.append(
                        os.add_dll_directory(str(binary_dir.resolve()))
                    )
                    os.environ["PATH"] = (
                        str(binary_dir.resolve())
                        + os.pathsep
                        + os.environ.get("PATH", "")
                    )
                runtime = nvidia / "cuda_runtime"
                if (runtime / "include").is_dir():
                    os.environ.setdefault("CUDA_PATH", str(runtime.resolve()))
        _configured = True
    import cupy

    return cupy


def device_array(tensor):
    cp = array_api()
    storage = tensor._tensor._storage
    if not isinstance(storage, cp.ndarray):
        raise TypeError("CuPy backend requires device-resident storage")
    return cp.lib.stride_tricks.as_strided(
        storage,
        shape=tensor.shape,
        strides=tuple(s * storage.itemsize for s in tensor._tensor.strides),
    )


def from_device(values, backend):
    from .tensor import Tensor

    cp = array_api()
    values = cp.ascontiguousarray(values, dtype=cp.float32)
    return Tensor.make(values.reshape(-1), tuple(values.shape), backend=backend)


class CupyOps(TensorOps):
    cuda = True
    device_storage = "cupy"

    @staticmethod
    def map(fn):
        expressions = {
            "neg": "-x",
            "id": "x",
            "relu": "x > 0 ? x : 0",
            "log": "logf(x + 1e-6f)",
            "exp": "expf(x)",
            "inv": "1.0f / x",
            "tanh": "tanhf(x)",
            "sigmoid": "x >= 0 ? 1.0f/(1.0f+expf(-x)) : expf(x)/(1.0f+expf(x))",
        }
        expression = expressions[fn.__name__]
        kernel = None

        def apply(a, out=None):
            nonlocal kernel
            cp = array_api()
            if kernel is None:
                kernel = cp.ElementwiseKernel(
                    "float32 x", "float32 y", "y = " + expression, "mt_" + fn.__name__
                )
            values = kernel(device_array(a))
            if out is None:
                return from_device(values, a.backend)
            device_array(out)[...] = values
            return out

        return apply

    @staticmethod
    def cmap(fn):
        return CupyOps.map(fn)

    @staticmethod
    def zip(fn):
        expressions = {
            "add": "x+y",
            "mul": "x*y",
            "lt": "x<y",
            "eq": "x==y",
            "is_close": "fabsf(x-y)<1e-2f",
            "relu_back": "x>0 ? y : 0",
            "log_back": "y/(x+1e-6f)",
            "inv_back": "-y/(x*x)",
            "pow": "powf(x,y)",
        }
        expression = expressions[fn.__name__]
        kernel = None

        def apply(a, b):
            nonlocal kernel
            cp = array_api()
            if a.backend is not b.backend:
                raise ValueError("CUDA operands must use the same backend")
            if kernel is None:
                kernel = cp.ElementwiseKernel(
                    "float32 x, float32 y",
                    "float32 z",
                    "z = " + expression,
                    "mt_" + fn.__name__,
                )
            return from_device(kernel(device_array(a), device_array(b)), a.backend)

        return apply

    @staticmethod
    def reduce(fn, start=0.0):
        if fn.__name__ not in ("add", "mul", "max"):
            raise NotImplementedError(fn.__name__)

        def apply(a, dim):
            cp = array_api()
            values = device_array(a)
            if fn.__name__ == "max":
                result = cp.maximum(values.max(axis=dim, keepdims=True), start)
            else:
                operation = cp.sum if fn.__name__ == "add" else cp.prod
                result = operation(values, axis=dim, keepdims=True, dtype=cp.float64)
                result = result + start if fn.__name__ == "add" else result * start
            return from_device(result, a.backend)

        return apply

    @staticmethod
    def matrix_multiply(a, b):
        if a.backend is not b.backend:
            raise ValueError("CUDA operands must use the same backend")
        return from_device(
            array_api().matmul(device_array(a), device_array(b)), a.backend
        )


def is_cupy(backend):
    return getattr(backend, "device_storage", None) == "cupy"


def storage_array(tensor):
    return device_array(tensor)


def tensor_array(values, backend):
    if not is_cupy(backend):
        raise NotImplementedError("Qwen3 requires the CupyOps GPU backend")
    return from_device(array_api().asarray(values), backend)


def device_info():
    cp = array_api()
    device = cp.cuda.Device()
    properties = cp.cuda.runtime.getDeviceProperties(device.id)
    name = properties["name"]
    return {
        "name": name.decode() if isinstance(name, bytes) else name,
        "compute_capability": device.compute_capability,
        "cupy": cp.__version__,
        "runtime_version": cp.cuda.runtime.runtimeGetVersion(),
        "driver_version": cp.cuda.runtime.driverGetVersion(),
        "total_memory_bytes": int(properties["totalGlobalMem"]),
        "storage": "device-resident float32",
    }
