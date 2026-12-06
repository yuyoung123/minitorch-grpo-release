"""CUDA parity with the actual Transformers 4.57.3 Qwen3."""

import tempfile
import unittest

import numba
import numpy as np
import torch
from transformers import Qwen3Config as HFConfig
from transformers import Qwen3ForCausalLM as HFModel

from minitorch import TensorBackend, tensor_from_numpy
from minitorch.cupy_ops import CupyOps, array_api, device_array
from minitorch.indexing import embedding_lookup, gather_last, index_select
from minitorch.nn import logsoftmax, silu, softmax
from minitorch.qwen3 import Qwen3Config, Qwen3ForCausalLM
from minitorch.qwen3_weights import load_state_dict


class Qwen3Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        numba.set_num_threads(2)
        if array_api().cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("Qwen3 validation requires a working CUDA GPU")
        cls.backend = TensorBackend(CupyOps)

    def tensor(self, value, grad=False):
        return tensor_from_numpy(
            np.asarray(value, dtype=np.float32),
            backend=self.backend,
            requires_grad=grad,
        )

    def models(self, tied=True, bias=False, backend=None):
        torch.manual_seed(17)
        cfg = HFConfig(
            vocab_size=37,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            rope_theta=1000000,
            tie_word_embeddings=tied,
            attention_bias=bias,
            attention_dropout=0,
            eos_token_id=2,
            pad_token_id=0,
        )
        cfg._attn_implementation = "eager"
        hf = HFModel(cfg).float().to("cuda").eval()
        mt = Qwen3ForCausalLM(
            Qwen3Config.from_dict(cfg.to_dict()), backend or self.backend
        )
        load_state_dict(
            mt, ((k, v.detach().cpu().numpy()) for k, v in hf.state_dict().items())
        )
        return hf, mt

    def test_full_model_hidden_states_and_logits(self):
        for tied, bias in ((True, False), (False, True)):
            with self.subTest(tied=tied, bias=bias):
                hf, mt = self.models(tied, bias)
                ids = np.array([[0, 0, 3, 7, 7], [3, 4, 9, 10, 11]])
                mask = np.array([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
                positions = np.maximum(mask.cumsum(1) - 1, 0)
                with torch.no_grad():
                    expected = hf(
                        torch.tensor(ids, device="cuda"),
                        attention_mask=torch.tensor(mask, device="cuda"),
                        position_ids=torch.tensor(positions, device="cuda"),
                        output_hidden_states=True,
                        use_cache=False,
                    )
                actual, states = mt(ids, mask, positions, output_hidden_states=True)
                # HF eager masks fully padded query rows with finite float32 min,
                # matching the explicitly constructed MiniTorch mask.
                for a, b in zip(states, expected.hidden_states):
                    np.testing.assert_allclose(
                        a.to_numpy(), b.cpu().numpy(), atol=2e-5, rtol=2e-5
                    )
                np.testing.assert_allclose(
                    actual.to_numpy(),
                    expected.logits.cpu().numpy(),
                    atol=2e-5,
                    rtol=2e-5,
                )

    def test_full_model_parameter_gradients(self):
        hf, mt = self.models()
        ids = np.array([[3, 4, 3], [7, 8, 9]])
        rng = np.random.default_rng(7)
        upstream = rng.normal(size=(2, 3, 37)).astype(np.float32)
        (
            hf(torch.tensor(ids, device="cuda"), use_cache=False).logits
            * torch.tensor(upstream, device="cuda")
        ).sum().backward()
        (mt(ids) * self.tensor(upstream)).sum().backward()
        reference = dict(hf.named_parameters())
        for name, p in mt.named_parameters():
            self.assertIsNotNone(p.value.grad, name)
            expected = reference[name].grad.cpu().numpy()
            if expected.ndim == 2 and name != "model.embed_tokens.weight":
                expected = expected.T
            np.testing.assert_allclose(
                p.value.grad.to_numpy(), expected, atol=3e-5, rtol=3e-4, err_msg=name
            )

    def test_cpu_backend_is_rejected(self):
        from minitorch import SimpleOps

        with self.assertRaisesRegex(NotImplementedError, "GPU"):
            self.models(backend=TensorBackend(SimpleOps))

    def test_backend_conversion_updates_dispatch_and_rejects_implicit_host_transfer(
        self,
    ):
        from minitorch import SimpleOps

        x = tensor_from_numpy(
            np.array([1, 2], np.float32), backend=TensorBackend(SimpleOps)
        )
        x._type_(self.backend)
        self.assertIs(x.f, self.backend)
        self.assertEqual(x.sum().item(), 3)
        with self.assertRaisesRegex(ValueError, "host transfer"):
            x._type_(TensorBackend(SimpleOps))
        self.assertIs(x.backend, self.backend)

    def test_indexing_repeated_indices_backward_and_validation(self):
        weight = self.tensor(np.arange(15).reshape(5, 3), True)
        embedding_lookup(weight, self.tensor([[1, 1, 4]])).sum().backward()
        expected = np.zeros((5, 3))
        expected[1] = 2
        expected[4] = 1
        np.testing.assert_array_equal(weight.grad.to_numpy(), expected)
        x = self.tensor(np.arange(12).reshape(2, 2, 3), True)
        index_select(x, self.tensor([2, 0, 2]), 2).sum().backward()
        np.testing.assert_array_equal(
            x.grad.to_numpy(), np.broadcast_to([1, 0, 2], (2, 2, 3))
        )
        value = self.tensor(np.arange(24).reshape(2, 3, 4), True)
        gathered = gather_last(value, self.tensor([[0, 1, 2], [3, 2, 1]]))
        gathered.sum().backward()
        self.assertEqual(float(value.grad.sum().item()), 6)
        with self.assertRaises(ValueError):
            embedding_lookup(weight, self.tensor([1.5]))
        with self.assertRaises(ValueError):
            index_select(x, self.tensor([3]), 2)

    def test_silu_softmax_backward_and_freeze(self):
        values = np.array([[-8, -1, 0, 2, 10]], np.float32)
        x = self.tensor(values, True)
        ref = torch.tensor(values, requires_grad=True, device="cuda")
        silu(x).sum().backward()
        torch.nn.functional.silu(ref).sum().backward()
        np.testing.assert_allclose(x.grad.to_numpy(), ref.grad.cpu().numpy(), atol=2e-6)
        x.requires_grad_(False)
        self.assertFalse(silu(x).requires_grad())
        np.testing.assert_allclose(
            softmax(x + 1000, 1).to_numpy(),
            torch.softmax(torch.tensor(values, device="cuda") + 1000, 1).cpu().numpy(),
            atol=2e-6,
        )
        _, model = self.models()
        model.requires_grad_(False)
        self.assertFalse(model([[1, 3]]).requires_grad())

    def test_full_vocabulary_logsoftmax_precision(self):
        values = np.random.default_rng(99).normal(size=(2, 151936)).astype(np.float32)
        for offset in (0, 1000):
            expected = (
                torch.log_softmax(torch.tensor(values + offset, device="cuda"), -1)
                .cpu()
                .numpy()
            )
            actual = logsoftmax(self.tensor(values + offset), 1).to_numpy()
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-6)

    def test_safetensors_reload_and_greedy_generation(self):
        hf, mt = self.models()
        with tempfile.TemporaryDirectory() as directory:
            hf.save_pretrained(directory)
            restored = Qwen3ForCausalLM.from_pretrained(directory, backend=self.backend)
            self.assertTrue(restored.weight_report["all_weights_loaded"])
            np.testing.assert_array_equal(
                restored([[3, 4]]).to_numpy(), mt([[3, 4]]).to_numpy()
            )
            ids = np.array([[3, 4, 5]])
            with torch.no_grad():
                expected = (
                    hf.generate(
                        torch.tensor(ids, device="cuda"),
                        max_new_tokens=4,
                        do_sample=False,
                        use_cache=False,
                    )
                    .cpu()
                    .numpy()
                )
            np.testing.assert_array_equal(
                restored.generate(ids, max_new_tokens=4), expected
            )

    def test_strict_weight_loading_and_config(self):
        hf, mt = self.models()
        pairs = [(k, v.detach().cpu().numpy()) for k, v in hf.state_dict().items()]
        with self.assertRaises(ValueError):
            load_state_dict(mt, pairs[:-2])
        with self.assertRaises(ValueError):
            load_state_dict(mt, pairs + [("unknown", np.zeros(1))])
        with self.assertRaises(ValueError):
            Qwen3Config.from_dict({"rope_scaling": {"type": "linear"}})
        with self.assertRaises(ValueError):
            mt([[1, 2]], attention_mask=[[0, 0]])
        # Official head dimensions deliberately differ from hidden_size / Q heads.
        config = Qwen3Config()
        self.assertEqual(config.num_attention_heads * config.head_dim, 2048)

    def test_kv_cache_matches_full_prefix_and_huggingface(self):
        hf, mt = self.models()
        mt.requires_grad_(False)
        ids = np.array([[0, 3, 4], [5, 6, 7]])
        mask = np.array([[0, 1, 1], [1, 1, 1]])
        positions = np.maximum(mask.cumsum(1) - 1, 0)
        logits, past = mt(ids, mask, positions, use_cache=True, logits_to_keep=1)
        for _ in range(4):
            expected = (
                hf(
                    torch.tensor(ids, device="cuda"),
                    attention_mask=torch.tensor(mask, device="cuda"),
                    position_ids=torch.tensor(positions, device="cuda"),
                    use_cache=False,
                )
                .logits[:, -1:]
                .detach()
                .cpu()
                .numpy()
            )
            np.testing.assert_allclose(
                logits.to_numpy(), expected, atol=2e-5, rtol=2e-5
            )
            token = expected[:, -1].argmax(-1)[:, None]
            ids = np.concatenate([ids, token], 1)
            mask = np.concatenate([mask, np.ones((2, 1), dtype=int)], 1)
            positions = np.maximum(mask.cumsum(1) - 1, 0)
            logits, past = mt(
                token,
                mask,
                positions[:, -1:],
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
        self.assertEqual(past[0][0].shape, (2, 2, 7, 8))
        mt.requires_grad_(True)
        with self.assertRaises(ValueError):
            mt([[3]], use_cache=True)

    def test_cached_batch_generation_matches_individual_and_hf(self):
        hf, mt = self.models()
        mt.requires_grad_(False)
        ids = np.array([[0, 3, 4], [5, 6, 7]])
        mask = np.array([[0, 1, 1], [1, 1, 1]])
        actual = mt.generate_batch(ids, mask, max_new_tokens=6)
        for i, prompt in enumerate(([3, 4], [5, 6, 7])):
            expected = hf.generate(
                torch.tensor([prompt], device="cuda"),
                max_new_tokens=6,
                do_sample=False,
                use_cache=True,
            )[0, len(prompt) :].tolist()
            self.assertEqual(actual[i], expected)
            self.assertEqual(
                actual[i],
                mt.generate([prompt], max_new_tokens=6)[0, len(prompt) :].tolist(),
            )

    def test_device_views_preserve_transposes_without_copy(self):
        cp = array_api()
        x = self.tensor(np.arange(12).reshape(3, 4))
        view = device_array(x.permute(1, 0))
        self.assertIsInstance(x._tensor._storage, cp.ndarray)
        self.assertEqual(view.data.ptr, x._tensor._storage.data.ptr)
        np.testing.assert_array_equal(cp.asnumpy(view), np.arange(12).reshape(3, 4).T)

    def test_device_residency_and_long_reductions(self):
        cp = array_api()
        x = self.tensor(np.ones((2, 151936), np.float32), True)
        y = x.sum(1)
        self.assertEqual(y.shape, (2, 1))
        self.assertIsInstance(y._tensor._storage, cp.ndarray)
        y.sum().backward()
        np.testing.assert_array_equal(y.to_numpy(), [[151936], [151936]])
        np.testing.assert_array_equal(x.grad.to_numpy(), np.ones(x.shape))

    def test_malformed_cache_is_rejected_with_a_clear_error(self):
        _, model = self.models()
        model.requires_grad_(False)
        for cache in ([None, None], [(), ()], [("bad", "bad"), ("bad", "bad")]):
            with self.assertRaises(ValueError):
                model([[1]], past_key_values=cache, use_cache=True)

    def test_attention_module_cannot_cache_a_training_graph(self):
        _, model = self.models()
        attention = getattr(model.model.layers, "0").self_attn
        x = self.tensor(np.ones((1, 2, 16)), True)
        mask = self.tensor(np.zeros((1, 1, 2, 2)))
        with self.assertRaises(ValueError):
            attention(x, mask, np.array([[0, 1]]), use_cache=True)

    def test_cached_batch_prunes_finished_rows_in_original_order(self):
        hf, mt = self.models()
        mt.requires_grad_(False)
        ids = np.array([[0, 3, 4], [5, 6, 7]])
        mask = np.array([[0, 1, 1], [1, 1, 1]])
        eos = int(
            hf(torch.tensor([[3, 4]], device="cuda"), use_cache=False)
            .logits[0, -1]
            .argmax()
        )
        actual = mt.generate_batch(ids, mask, max_new_tokens=5, eos_token_id=eos)
        self.assertEqual(len(actual[0]), 1)
        self.assertGreater(len(actual[1]), 1)
        for i, prompt in enumerate(([3, 4], [5, 6, 7])):
            expected = hf.generate(
                torch.tensor([prompt], device="cuda"),
                max_new_tokens=5,
                do_sample=False,
                eos_token_id=eos,
            )[0, len(prompt) :].tolist()
            self.assertEqual(actual[i], expected)


if __name__ == "__main__":
    unittest.main()
