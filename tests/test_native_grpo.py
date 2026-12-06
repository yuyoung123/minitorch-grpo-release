"""GPU numerical and end-to-end contracts for native GRPO."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from minitorch import Qwen3Config, Qwen3ForCausalLM, TensorBackend, tensor_from_numpy
from minitorch.cupy_ops import CupyOps
from minitorch.grpo import advantages, objective, sample_groups
from minitorch.grpo_training import GRPOTrainer
from minitorch.lora import inject_lora


def tiny(seed=71):
    np.random.seed(seed)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=7,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            max_position_embeddings=32,
            bos_token_id=1,
            eos_token_id=1,
        )
    )
    tensors = {}

    def walk(m, prefix=""):
        for n, child in m._modules.items():
            path = prefix + "." + n if prefix else n
            if n in ("q_proj", "v_proj"):
                a, b = child.weight.value.shape
                tensors[path] = (
                    np.random.normal(0, 0.1, (a, 2)).astype("float32"),
                    np.zeros((2, b), "float32"),
                )
            else:
                walk(child, path)

    walk(model)
    inject_lora(model, 2, 4, tensors, targets=("q_proj", "v_proj"))
    return model


class NativeGRPO(unittest.TestCase):
    def test_advantages(self):
        np.testing.assert_allclose(
            advantages([0, 1, 2, 2], 2), [-0.7070068, 0.7070068, 0, 0], atol=1e-7
        )
        for r, g in [([1], 1), ([1, 2, 3], 2), ([np.nan, 1], 2)]:
            with self.assertRaises(ValueError):
                advantages(r, g)

    def test_objective_value_and_gradient(self):
        backend = TensorBackend(CupyOps)
        old = np.full((2, 3), -2.0, np.float32)
        cur = old + np.log(np.array([[1.4, 0.6, 1.1], [0.6, 1.4, 1.1]], np.float32))
        ref = old + 0.1
        mask = np.array([[1, 1, 0], [1, 1, 1]], np.float32)
        adv = np.array([1, -1], np.float32)
        t = lambda x: tensor_from_numpy(x, backend=backend)
        current = t(cur)
        current.requires_grad_(True)
        loss, _ = objective(current, t(old), t(ref), adv, mask)
        loss.backward()
        x = torch.tensor(cur, requires_grad=True)
        ratio = (x - torch.tensor(old)).exp()
        delta = torch.tensor(ref) - x
        expected = (
            (
                -torch.minimum(
                    ratio * torch.tensor(adv[:, None]),
                    ratio.clamp(0.8, 1.2) * torch.tensor(adv[:, None]),
                )
                + 0.04 * (delta.exp() - delta - 1)
            )
            * torch.tensor(mask)
        ).sum(1) / torch.tensor(mask.sum(1))
        expected = expected.mean()
        expected.backward()
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)
        np.testing.assert_allclose(
            current.grad.to_numpy(), x.grad.numpy(), atol=2e-6, rtol=2e-5
        )

    def test_training_checkpoint_exact_continuation(self):
        reward = lambda rows: [float(sum(row) % 2) for row in rows]
        trainer = GRPOTrainer(tiny(), reward, seed=42)
        before = {n: p.value.to_numpy().copy() for n, p in trainer.parameters.items()}
        metrics = trainer.train_batch([[2, 3], [4]], group_size=4, max_new_tokens=3)
        self.assertTrue(
            any(
                np.any(before[n] != p.value.to_numpy())
                for n, p in trainer.parameters.items()
            )
        )
        self.assertTrue(all(np.isfinite(m["loss"]) for m in metrics))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.npz"
            trainer.save(path)
            other = GRPOTrainer(tiny(), reward, seed=1)
            other.load(path)
            a = trainer.train_batch([[2, 3]], group_size=4, max_new_tokens=3)
            b = other.train_batch([[2, 3]], group_size=4, max_new_tokens=3)
            self.assertEqual(a, b)
            for n, p in trainer.parameters.items():
                np.testing.assert_array_equal(
                    p.value.to_numpy(), other.parameters[n].value.to_numpy()
                )

    def test_sampling_masks_and_frozen_restore(self):
        model = tiny()
        _ids, attention, mask, completions = sample_groups(
            model, [[2], [3, 4]], 2, 3, np.random.default_rng(1)
        )
        for row, completion in enumerate(completions):
            self.assertEqual(int(mask[row].sum()), len(completion))
            self.assertEqual(
                int(attention[row].sum()), len(completion) + (1 if row < 2 else 2)
            )
            if 1 in completion:
                self.assertEqual(completion[-1], 1)
        self.assertEqual(sum(p.value.requires_grad() for p in model.parameters()), 4)


class NativeTRLParity(unittest.TestCase):
    def test_installed_trl_loss_and_gradient(self):
        from unittest.mock import patch

        from tests.test_objective import ObjectiveContract

        fixture = ObjectiveContract()
        fixture.setUp()
        try:
            trainer = fixture.trainer
            inputs = fixture.fixed_inputs()
            old = np.full((4, 3), -2.0, np.float32)
            current = old + np.log(
                np.array(
                    [
                        [1.4, 0.6, 1.1],
                        [0.6, 1.4, 1.1],
                        [0.9, 1.3, 0.7],
                        [0.9, 1.3, 0.7],
                    ],
                    np.float32,
                )
            )
            ref = old + 0.1
            inputs.update(
                old_per_token_logps=torch.tensor(old),
                ref_per_token_logps=torch.tensor(ref),
            )
            x = torch.tensor(current, requires_grad=True)
            with patch.object(
                trainer,
                "_get_per_token_logps_and_entropies",
                return_value=(x, torch.zeros_like(x)),
            ):
                expected = trainer.compute_loss(trainer.model, inputs)
            expected.backward()
            backend = TensorBackend(CupyOps)
            t = lambda a: tensor_from_numpy(np.asarray(a, np.float32), backend=backend)
            actual = t(current)
            actual.requires_grad_(True)
            loss, _ = objective(
                actual,
                t(old),
                t(ref),
                inputs["advantages"].numpy(),
                inputs["completion_mask"].numpy(),
                beta=trainer.beta,
            )
            loss.backward()
            self.assertAlmostEqual(loss.item(), expected.item(), places=6)
            np.testing.assert_allclose(
                actual.grad.to_numpy(), x.grad.numpy(), atol=2e-6, rtol=2e-5
            )
        finally:
            fixture.doCleanups()


class NativeIsolation(unittest.TestCase):
    def test_reference_ignores_adapter_and_restores_on_exception(self):
        from minitorch.grpo import frozen, selected_logps

        model = tiny()
        ids = np.array([[2, 3, 4]])
        mask = np.ones_like(ids)
        with frozen(model, disable_adapter=True):
            baseline = selected_logps(model, ids, mask).to_numpy()
        parameters = {
            n: p for n, p in model.named_parameters() if p.value.requires_grad()
        }
        for n, p in parameters.items():
            if "lora_B" in n:
                p.update(
                    tensor_from_numpy(
                        np.full(p.value.shape, 0.3, np.float32), backend=model.backend
                    )
                )
        with frozen(model, disable_adapter=True):
            other = selected_logps(model, ids, mask).to_numpy()
        np.testing.assert_array_equal(baseline, other)
        with self.assertRaises(RuntimeError), frozen(model, disable_adapter=True):
            raise RuntimeError("injected")
        self.assertTrue(all(p.value.requires_grad() for p in parameters.values()))

    def test_checkpoint_rejects_different_base_before_mutating(self):
        reward = lambda rows: [0.0 for row in rows]
        trainer = GRPOTrainer(tiny(71), reward)
        other = GRPOTrainer(tiny(73), reward)
        original = {n: p.value.to_numpy().copy() for n, p in other.parameters.items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.npz"
            trainer.save(path)
            with self.assertRaises(ValueError):
                other.load(path)
        for n, p in other.parameters.items():
            np.testing.assert_array_equal(original[n], p.value.to_numpy())


class NativeTailLogps(unittest.TestCase):
    def test_tail_matches_full_values_and_adapter_gradients(self):
        from minitorch.grpo import selected_logps

        model = tiny()
        ids = np.array([[2, 3, 4, 5], [4, 3, 2, 6]])
        mask = np.ones_like(ids)
        parameters = {
            n: p for n, p in model.named_parameters() if p.value.requires_grad()
        }
        full = selected_logps(model, ids, mask)
        from minitorch.indexing import index_select

        tail = index_select(
            full, tensor_from_numpy(np.array([2]), backend=model.backend), 1
        )
        tail.sum().backward()
        expected = {n: p.value.grad.to_numpy().copy() for n, p in parameters.items()}
        for p in parameters.values():
            p.value.grad = None
        actual = selected_logps(model, ids, mask, start=2)
        np.testing.assert_allclose(actual.to_numpy(), tail.to_numpy(), atol=1e-6)
        actual.sum().backward()
        for n, p in parameters.items():
            np.testing.assert_allclose(
                p.value.grad.to_numpy(), expected[n], atol=2e-6, rtol=2e-5
            )


class NativeMemoryContracts(unittest.TestCase):
    def test_cached_sampling_matches_uncached_seed(self):
        model = tiny()
        a = sample_groups(
            model, [[2, 3], [4]], 4, 6, np.random.default_rng(71), use_cache=True
        )
        b = sample_groups(
            model, [[2, 3], [4]], 4, 6, np.random.default_rng(71), use_cache=False
        )
        for x, y in zip(a[:3], b[:3]):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(a[3], b[3])

    def test_microbatch_accumulation_matches_full_group_update(self):
        a = GRPOTrainer(tiny(), lambda rows: [], lr=5e-4)
        b = GRPOTrainer(tiny(), lambda rows: [], lr=5e-4)
        ids, att, mask, _ = sample_groups(
            a.model, [[2, 3], [4]], 2, 4, np.random.default_rng(42)
        )
        rewards = np.array([0.0, 1.0, 1.0, 0.0], np.float32)
        ma = a.update_rollout(ids, att, mask, rewards, 2, micro_batch_size=1)
        mb = b.update_rollout(ids, att, mask, rewards, 2, micro_batch_size=4)
        for x, y in zip(ma, mb):
            self.assertAlmostEqual(x["loss"], y["loss"], places=6)
        for n, p in a.parameters.items():
            np.testing.assert_allclose(
                p.value.to_numpy(),
                b.parameters[n].value.to_numpy(),
                atol=2e-6,
                rtol=2e-5,
            )

    def test_resume_cursor_scheduler_and_sampling(self):
        a = GRPOTrainer(tiny(), lambda rows: [float(sum(r) % 2) for r in rows], lr=5e-4)
        a.lr_schedule = lambda step: 5e-4 * min(1.0, step / 3)
        a.train_batch([[2, 3]], group_size=4, max_new_tokens=4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.npz"
            a.save(path, run_state={"next_rollout": 1})
            b = GRPOTrainer(tiny(), a.reward)
            b.lr_schedule = a.lr_schedule
            self.assertEqual(b.load(path), {"next_rollout": 1})
            ma = a.train_batch([[4]], group_size=4, max_new_tokens=4)
            mb = b.train_batch([[4]], group_size=4, max_new_tokens=4)
            self.assertEqual(ma, mb)


class NativeModelTrajectoryParity(unittest.TestCase):
    def test_two_updates_match_hf_peft_and_torch_adamw(self):
        from peft import LoraConfig, get_peft_model

        from minitorch.lora import initialize_lora
        from tests.test_qwen3 import Qwen3Parity

        fixture = Qwen3Parity()
        fixture.backend = TensorBackend(CupyOps)
        hf, mt = fixture.models()
        mt.model.gradient_checkpointing = True
        hf = hf.cpu()
        initialize_lora(mt, rank=2, alpha=4, seed=71, targets=("q_proj", "v_proj"))
        hf = get_peft_model(
            hf,
            LoraConfig(
                r=2,
                lora_alpha=4,
                lora_dropout=0.0,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        hp = dict(hf.named_parameters())
        parameters = {n: p for n, p in mt.named_parameters() if p.value.requires_grad()}
        mapping = {n: "base_model.model." + n + ".default.weight" for n in parameters}
        with torch.no_grad():
            for n, p in parameters.items():
                hp[mapping[n]].copy_(torch.tensor(p.value.to_numpy().T))
                np.testing.assert_array_equal(
                    p.value.to_numpy(), hp[mapping[n]].numpy().T
                )
        ids = np.array([[3, 4, 5, 6], [3, 4, 7, 8], [9, 3, 4, 5], [9, 3, 8, 7]])
        att = np.ones_like(ids)
        mask = np.array([[0, 1, 1]] * 4, np.float32)
        rewards = np.array([0.0, 1.0, 1.0, 0.0], np.float32)
        trainer = GRPOTrainer(mt, lambda rows: [], lr=5e-4, max_grad_norm=1.0)
        # Capture the boundary before clipping and after EACH optimizer update.
        traces = []
        initial_parameters = {
            n: p.value.to_numpy().copy() for n, p in parameters.items()
        }
        original_clip = trainer._clip_gradients
        original_step = trainer.optimizer.step

        def capture_clip():
            traces.append(
                {
                    "raw": {
                        n: p.value.grad.to_numpy().copy() for n, p in parameters.items()
                    }
                }
            )
            norm = original_clip()
            traces[-1]["clipped"] = {
                n: p.value.grad.to_numpy().copy() for n, p in parameters.items()
            }
            return norm

        def capture_step():
            original_step()
            traces[-1]["state_steps"] = {
                n: trainer.optimizer.states[n]["step"] for n in parameters
            }
            traces[-1]["parameters"] = {
                n: p.value.to_numpy().copy() for n, p in parameters.items()
            }
            for key in ("exp_avg", "exp_avg_sq"):
                traces[-1][key] = {
                    n: trainer.optimizer.states[n][key].to_numpy().copy()
                    for n in parameters
                }

        trainer._clip_gradients = capture_clip
        trainer.optimizer.step = capture_step
        native = trainer.update_rollout(
            ids, att, mask, rewards, 2, iterations=2, micro_batch_size=1
        )
        tids = torch.tensor(ids)

        def logps():
            logits = hf(tids, use_cache=False).logits[:, :-1]
            return logits.log_softmax(-1).gather(-1, tids[:, 1:, None]).squeeze(-1)

        with torch.no_grad():
            old = logps()
        with hf.disable_adapter(), torch.no_grad():
            ref = logps()
        # B starts at zero, so the initial old policy is the base reference.
        adv = torch.tensor(advantages(rewards, 2)[:, None])
        m = torch.tensor(mask)
        optimizer = torch.optim.AdamW(
            [hp[mapping[n]] for n in parameters],
            lr=5e-4,
            eps=1e-8,
            weight_decay=0.0,
            foreach=False,
            fused=False,
        )
        # Use the installed, pinned TRL implementation, including its real
        # model forward/log-probability path; no surrogate objective is copied.
        from tests.test_objective import ObjectiveContract

        contract = ObjectiveContract()
        contract.setUp()
        self.addCleanup(contract.doCleanups)
        reference = contract.trainer
        reference.model = hf
        inputs = {
            "prompt_ids": tids[:, :2],
            "prompt_mask": torch.ones_like(tids[:, :2]),
            "completion_ids": tids[:, 2:],
            "completion_mask": m[:, 1:],
            "advantages": adv[:, 0],
            "old_per_token_logps": old[:, 1:],
            "ref_per_token_logps": ref[:, 1:],
        }
        self.assertEqual(len(traces), 2)
        self.alignment_summary = []
        for index, metric in enumerate(native):
            optimizer.zero_grad()
            loss = reference.compute_loss(hf, inputs)
            loss.backward()
            self.assertAlmostEqual(metric["loss"], loss.item(), places=5)
            for n in parameters:
                np.testing.assert_allclose(
                    traces[index]["raw"][n],
                    hp[mapping[n]].grad.numpy().T,
                    atol=3e-6,
                    rtol=3e-4,
                    err_msg=f"step {index + 1} raw {n}",
                )
            reference_raw = {
                n: hp[mapping[n]].grad.numpy().T.copy() for n in parameters
            }
            norm = torch.nn.utils.clip_grad_norm_(
                [hp[mapping[n]] for n in parameters], 1.0
            )
            self.assertAlmostEqual(metric["grad_norm"], norm.item(), places=4)
            for n in parameters:
                np.testing.assert_allclose(
                    traces[index]["clipped"][n],
                    hp[mapping[n]].grad.numpy().T,
                    atol=3e-6,
                    rtol=3e-4,
                    err_msg=f"step {index + 1} clipped {n}",
                )
            optimizer.step()
            previous = (
                initial_parameters if index == 0 else traces[index - 1]["parameters"]
            )
            update_change = max(
                float(np.max(np.abs(traces[index]["parameters"][n] - previous[n])))
                for n in parameters
            )
            self.assertGreater(update_change, 0.0)
            self.assertTrue(
                all(step == index + 1 for step in traces[index]["state_steps"].values())
            )
            self.alignment_summary.append(
                {
                    "adapter_max_abs_step_change": update_change,
                    "step": index + 1,
                    "native_loss": metric["loss"],
                    "trl_loss": loss.item(),
                    "native_raw_grad_norm": metric["grad_norm"],
                    "trl_raw_grad_norm": norm.item(),
                    "raw_gradient_max_abs_error": max(
                        float(
                            np.max(np.abs(traces[index]["raw"][n] - reference_raw[n]))
                        )
                        for n in parameters
                    ),
                    "parameter_max_abs_error": max(
                        float(
                            np.max(
                                np.abs(
                                    traces[index]["parameters"][n]
                                    - hp[mapping[n]].detach().numpy().T
                                )
                            )
                        )
                        for n in parameters
                    ),
                    "moment_max_abs_error": {
                        key: max(
                            float(
                                np.max(
                                    np.abs(
                                        traces[index][key][n]
                                        - optimizer.state[hp[mapping[n]]][key].numpy().T
                                    )
                                )
                            )
                            for n in parameters
                        )
                        for key in ("exp_avg", "exp_avg_sq")
                    },
                }
            )
            for n in parameters:
                expected = hp[mapping[n]]
                self.assertEqual(optimizer.state[expected]["step"].item(), index + 1)
                np.testing.assert_allclose(
                    traces[index]["parameters"][n],
                    expected.detach().numpy().T,
                    atol=3e-6,
                    rtol=3e-5,
                    err_msg=f"step {index + 1} parameter {n}",
                )
                for key in ("exp_avg", "exp_avg_sq"):
                    np.testing.assert_allclose(
                        traces[index][key][n],
                        optimizer.state[expected][key].numpy().T,
                        atol=3e-7,
                        rtol=3e-4,
                        err_msg=f"step {index + 1} {key} {n}",
                    )


class NativeCheckpointing(unittest.TestCase):
    def test_recomputed_layer_matches_full_graph_updates(self):
        a = GRPOTrainer(tiny(), lambda rows: [], lr=5e-4)
        b = GRPOTrainer(tiny(), lambda rows: [], lr=5e-4)
        b.model.model.gradient_checkpointing = True
        ids, att, mask, _ = sample_groups(
            a.model, [[2, 3], [4]], 2, 5, np.random.default_rng(42)
        )
        rewards = np.array([0.0, 1.0, 1.0, 0.0], np.float32)
        ma = a.update_rollout(ids, att, mask, rewards, 2, iterations=3)
        mb = b.update_rollout(ids, att, mask, rewards, 2, iterations=3)
        for x, y in zip(ma, mb):
            self.assertAlmostEqual(x["loss"], y["loss"], places=6)
        for n, p in a.parameters.items():
            np.testing.assert_allclose(
                p.value.to_numpy(),
                b.parameters[n].value.to_numpy(),
                atol=2e-6,
                rtol=2e-5,
                err_msg=n,
            )
            np.testing.assert_allclose(
                a.optimizer.states[n]["exp_avg"].to_numpy(),
                b.optimizer.states[n]["exp_avg"].to_numpy(),
                atol=1e-7,
                rtol=1e-5,
                err_msg=n,
            )


class CleanupContracts(unittest.TestCase):
    def test_invalid_update_settings_do_not_sample(self):
        from unittest.mock import patch

        trainer = GRPOTrainer(tiny(), lambda rows: [])
        with patch("minitorch.grpo_training.sample_groups") as sampler:
            with self.assertRaises(ValueError):
                trainer.train_batch([[2]], iterations=0)
            sampler.assert_not_called()
        trainer.reward = None
        with self.assertRaises(ValueError):
            trainer.train_batch([[2]])

    def test_invalid_completion_mask_rejected_before_forward(self):
        trainer = GRPOTrainer(tiny())
        with self.assertRaises(ValueError):
            trainer.update_rollout(
                np.array([[2, 3], [2, 4]]), np.ones((2, 2)), np.zeros((2, 1)), [0, 1], 2
            )

    def test_invalid_adapter_inputs_preserve_base_flags(self):
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=7,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=4,
                max_position_embeddings=32,
            )
        )
        before = [p.value.requires_grad() for p in model.parameters()]
        tensors = {
            "model.layers.0.self_attn.q_proj": (np.zeros((8, 2)), np.zeros((2, 8))),
            "model.layers.0.self_attn.v_proj": (np.zeros((7, 2)), np.zeros((2, 4))),
        }
        with self.assertRaises(ValueError):
            inject_lora(model, 2, 4, tensors, targets=("q_proj", "v_proj"))
        self.assertEqual(before, [p.value.requires_grad() for p in model.parameters()])

    def test_adamw_initializes_moments_only_once(self):
        from unittest.mock import patch

        from minitorch.tensor import Tensor

        trainer = GRPOTrainer(tiny())
        parameter = next(iter(trainer.parameters.values()))
        from minitorch.lora import LoRAAdamW

        optimizer = LoRAAdamW({"p": parameter})
        zeros = Tensor.zeros
        with patch.object(
            Tensor, "zeros", autospec=True, side_effect=zeros
        ) as allocate:
            for _ in range(2):
                parameter.value.grad = tensor_from_numpy(
                    np.ones(parameter.value.shape, np.float32),
                    backend=trainer.model.backend,
                )
                optimizer.step()
            self.assertEqual(allocate.call_count, 2)
