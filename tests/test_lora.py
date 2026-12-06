"""Independent optimizer and adapter contract checks, no pretrained weights."""

import unittest

import numba
import numpy as np
import torch

from minitorch import TensorBackend, tensor_from_numpy
from minitorch.cupy_ops import CupyOps
from minitorch.lora import LoRAAdamW, LoRALinear
from minitorch.module import Parameter
from minitorch.modules_qwen3 import Qwen3Linear


class LoRAContracts(unittest.TestCase):
    def setUp(self):
        numba.set_num_threads(2)
        self.backend = TensorBackend(CupyOps)

    def test_adamw_identical_gradients_near_epsilon_two_steps(self):
        # Near-zero gradients distinguish sqrt(v_hat)+eps from sqrt(v)+eps.
        initial = np.array([[0.1, -0.2, 0.0, 0.7, -0.1]], np.float32)
        p = Parameter(tensor_from_numpy(initial.copy(), backend=self.backend))
        ref = torch.nn.Parameter(torch.tensor(initial.copy()))
        for decay in [0.0, 0.1]:
            p.update(tensor_from_numpy(initial.copy(), backend=self.backend))
            with torch.no_grad():
                ref.copy_(torch.tensor(initial))
            opt = LoRAAdamW({"p": p}, lr=0.001, weight_decay=decay)
            ropt = torch.optim.AdamW(
                [ref],
                lr=0.001,
                eps=1e-8,
                weight_decay=decay,
                foreach=False,
                fused=False,
            )
            for grad in [
                np.array([[0.0, 1e-10, 1e-8, -1e-5, 0.3]], np.float32),
                np.array([[0.2, -1e-8, 3e-9, 2e-5, -0.1]], np.float32),
            ]:
                p.value.grad = tensor_from_numpy(grad, backend=self.backend)
                ref.grad = torch.tensor(grad)
                opt.step()
                ropt.step()
                np.testing.assert_allclose(
                    p.value.to_numpy(), ref.detach().numpy(), atol=2e-7, rtol=2e-6
                )
                for key in ("exp_avg", "exp_avg_sq"):
                    np.testing.assert_allclose(
                        opt.states["p"][key].to_numpy(),
                        ropt.state[ref][key].numpy(),
                        atol=2e-8,
                        rtol=2e-6,
                    )
                self.assertFalse(opt.states["p"]["exp_avg"].requires_grad())
                self.assertTrue(p.value.is_leaf())

    def test_zero_b_is_base_and_freezes_base(self):
        base = Qwen3Linear(3, 4, self.backend)
        layer = LoRALinear(
            base, 2, 4, np.ones((3, 2), np.float32), np.zeros((2, 4), np.float32)
        )
        x = tensor_from_numpy(np.ones((1, 2, 3), np.float32), backend=self.backend)
        np.testing.assert_array_equal(layer(x).to_numpy(), base(x).to_numpy())
        layer(x).sum().backward()
        np.testing.assert_array_equal(
            layer.lora_A.value.grad.to_numpy(), np.zeros((3, 2))
        )
        self.assertTrue(np.any(layer.lora_B.value.grad.to_numpy() != 0))
        self.assertIsNone(base.weight.value.grad)

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            LoRALinear(
                Qwen3Linear(3, 4, self.backend), 2, 4, np.ones((2, 3)), np.zeros((2, 4))
            )


if __name__ == "__main__":
    unittest.main()
