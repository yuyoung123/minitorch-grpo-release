"""MiniTorch: course autodiff/tensor library extended with Qwen3, LoRA and GRPO."""

# ruff: noqa: F401, F403, I001
# Import order matters here: later star imports intentionally shadow earlier names.

# Scalar autodiff (course modules 0-1).
import minitorch.scalar_functions as scalar_functions

from .autodiff import *
from .cuda_ops import *
from .datasets import datasets
from .fast_conv import *

# Fast CPU backends and modules (course module 3).
from .fast_ops import *
from .module import *

# Neural-network ops and optimizers (course module 4).
from .nn import *
from .optim import *
from .scalar import Scalar, ScalarHistory, derivative_check
from .scalar_functions import ScalarFunction

# Tensors (course module 2).
from .tensor import *
from .tensor_data import *
from .tensor_functions import *
from .tensor_ops import *
from .testing import MathTest, MathTestVariable  # type: ignore

# HW3 decoder-only transformer.
from .transformer import *

# Project additions: Qwen3 model, indexing kernels and CuPy backend.
from .qwen3 import Qwen3Config, Qwen3ForCausalLM
from .indexing import embedding_lookup, index_select, gather_last
from .cupy_ops import CupyOps

version = "0.4"
