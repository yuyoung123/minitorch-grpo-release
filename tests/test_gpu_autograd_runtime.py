"""GPU runtime contracts independent of GRPO orchestration."""

import unittest

import numpy as np

from minitorch import TensorBackend, tensor_from_numpy
from minitorch.cupy_ops import CupyOps


class NativeEngineContracts(unittest.TestCase):
    def test_frozen_matmul_skips_weight_gradient_product(self):
        from unittest.mock import patch

        backend = TensorBackend(CupyOps)
        x = tensor_from_numpy(
            np.ones((2, 3), np.float32), backend=backend, requires_grad=True
        )
        w = tensor_from_numpy(np.ones((3, 4), np.float32), backend=backend)
        original = backend.matrix_multiply
        with patch.object(backend, "matrix_multiply", wraps=original) as mm:
            (x @ w).sum().backward()
            self.assertEqual(mm.call_count, 2)
        np.testing.assert_array_equal(x.grad.to_numpy(), np.full((2, 3), 4.0))
        self.assertIsNone(w.grad)


class ScalarStorageContracts(unittest.TestCase):
    def test_cached_constants_have_independent_histories(self):
        backend = TensorBackend(CupyOps)
        x = tensor_from_numpy(np.ones((2, 3), np.float32), backend=backend)
        first = x._ensure_tensor(2.0)
        second = x._ensure_tensor(2.0)
        self.assertIsNot(first, second)
        self.assertEqual(
            first._tensor._storage.data.ptr, second._tensor._storage.data.ptr
        )
        first.requires_grad_(True)
        self.assertFalse(second.requires_grad())
