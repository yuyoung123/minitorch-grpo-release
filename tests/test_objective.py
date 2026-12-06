"""Offline numerical checks against the actual pinned TRL implementation.

These are small analytic/CPU regression tests, not cross-framework parity data
exports. Only sampling is mocked; TRL constructs masks, advantages and caches.
"""

import math
import tempfile
import unittest
from unittest.mock import patch

import torch
from datasets import Dataset
from peft import LoraConfig
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
    set_seed,
)
from trl import GRPOTrainer

from trl_reference.config import Config
from trl_reference.run import reset_generation_defaults, training_args


class ObjectiveContract(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        set_seed(71)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        backend = Tokenizer(
            WordLevel(
                {
                    "<pad>": 0,
                    "<eos>": 1,
                    "<unk>": 2,
                    "math": 3,
                    "answer": 4,
                    "one": 5,
                    "two": 6,
                },
                unk_token="<unk>",
            )
        )
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token="<pad>",
            eos_token="<eos>",
            unk_token="<unk>",
            padding_side="left",
        )
        tokenizer.model_input_names = ["input_ids", "attention_mask"]
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=7,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                max_position_embeddings=64,
                pad_token_id=0,
                eos_token_id=1,
                bos_token_id=1,
            )
        )
        model.config._name_or_path = "offline-tiny-qwen3"
        reset_generation_defaults(model)
        config = Config(
            device="cpu",
            max_steps=2,
            num_generations=2,
            micro_batch_size=2,
            gradient_accumulation_steps=2,
            max_completion_length=3,
            profile=False,
        )
        args = training_args(config, self.directory.name)
        args.disable_tqdm = True

        def fixed_reward(completions, **kwargs):
            self.assertEqual(len(completions), 4)
            # One mixed group and one constant group, never used for real runs.
            return [0.0, 1.0, 1.0, 1.0]

        self.trainer = GRPOTrainer(
            model=model,
            args=args,
            processing_class=tokenizer,
            reward_funcs=fixed_reward,
            train_dataset=Dataset.from_dict({"prompt": ["math", "math answer"]}),
            peft_config=LoraConfig(
                r=2,
                lora_alpha=4,
                lora_dropout=0.0,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        self.trainer.current_gradient_accumulation_steps = 1

    @staticmethod
    def fixed_inputs():
        return {
            "prompt_ids": torch.tensor([[0, 3], [3, 4], [0, 3], [3, 4]]),
            "prompt_mask": torch.tensor([[0, 1], [1, 1], [0, 1], [1, 1]]),
            "completion_ids": torch.tensor(
                [[5, 1, 0], [6, 5, 1], [5, 6, 1], [6, 1, 0]]
            ),
            "completion_mask": torch.tensor(
                [[1, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 0]]
            ),
            "advantages": torch.tensor([0.7070068, -0.7070068, 0.0, 0.0]),
        }

    def test_trl_loss_and_gradient_match_scalar_piecewise_formula(self):
        trainer = self.trainer
        inputs = self.fixed_inputs()
        inputs["completion_mask"] = torch.tensor(
            [[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 1, 1]]
        )
        inputs["advantages"] = torch.tensor([1.0, -1.0, 0.0, 2.0], dtype=torch.float64)
        old = torch.full((4, 3), -2.0, dtype=torch.float64)
        ratios = torch.tensor(
            [[1.4, 0.6, 1.1], [0.6, 1.4, 1.1], [0.9, 1.3, 0.7], [0.9, 1.3, 0.7]],
            dtype=torch.float64,
        )
        logps = (old + ratios.log()).requires_grad_()
        ref = old + torch.tensor(
            [[0.2, -0.1, 0.3], [-0.2, 0.1, 0.0], [0.4, -0.3, 0.2], [0.1, 0.2, -0.1]],
            dtype=torch.float64,
        )
        inputs.update(old_per_token_logps=old, ref_per_token_logps=ref)
        trainer.current_gradient_accumulation_steps = 2

        # Independent scalar calculation and analytic derivative. In particular,
        # negative advantages clip at the lower bound, positives at the upper.
        expected_loss = 0.0
        expected_grad = torch.zeros_like(logps)
        for row, advantage in enumerate(inputs["advantages"].tolist()):
            length = int(inputs["completion_mask"][row].sum())
            normalizer = 4 * length * 2
            for col in range(3):
                if not inputs["completion_mask"][row, col]:
                    continue
                current = float(logps[row, col].detach())
                ratio = math.exp(current - float(old[row, col]))
                clipped = (advantage > 0 and ratio > 1.2) or (
                    advantage < 0 and ratio < 0.8
                )
                effective_ratio = (1.2 if advantage > 0 else 0.8) if clipped else ratio
                ref_delta = float(ref[row, col]) - current
                kl = math.exp(ref_delta) - ref_delta - 1.0
                expected_loss += (
                    -advantage * effective_ratio + trainer.beta * kl
                ) / normalizer
                policy_derivative = 0.0 if clipped else -advantage * ratio
                expected_grad[row, col] = (
                    policy_derivative + trainer.beta * (1.0 - math.exp(ref_delta))
                ) / normalizer

        # Inject only the selected token log-probabilities, exercising TRL's
        # real objective, clipping, KL, reduction and autograd implementation.
        with patch.object(
            trainer,
            "_get_per_token_logps_and_entropies",
            return_value=(logps, torch.zeros_like(logps)),
        ):
            loss = trainer.compute_loss(trainer.model, inputs)
        loss.backward()
        self.assertAlmostEqual(loss.item(), expected_loss, places=13)
        torch.testing.assert_close(logps.grad, expected_grad, rtol=1e-12, atol=1e-12)
        self.assertTrue(
            torch.equal(
                logps.grad[inputs["completion_mask"] == 0],
                torch.zeros_like(logps.grad[inputs["completion_mask"] == 0]),
            )
        )
        self.assertNotEqual(logps.grad[2, 0].item(), 0.0)  # zero advantage, nonzero KL

    def test_trl_log_probs_use_previous_position_and_completion_targets(self):
        trainer = self.trainer
        inputs = self.fixed_inputs()
        ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
        mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
        actual, _ = trainer._get_per_token_logps_and_entropies(
            trainer.model, ids, mask, logits_to_keep=3
        )
        # Full model output supplies an independent indexing oracle. The first
        # completion is predicted at the final prompt position P-1, not at P.
        logits = trainer.model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).logits
        expected = (
            torch.log_softmax(logits[:, 1:4, :], dim=-1)
            .gather(-1, inputs["completion_ids"].unsqueeze(-1))
            .squeeze(-1)
        )
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        self.assertTrue(actual.requires_grad)

    @staticmethod
    def fixed_generation(input_ids, **kwargs):
        # Tokens after the first EOS must be removed, even if they are non-pad.
        # The third completion lacks EOS and must remain usable (truncation).
        completions = input_ids.new_tensor([[5, 1, 6], [6, 5, 1], [5, 6, 5], [6, 1, 1]])
        return torch.cat([input_ids, completions], dim=1)

    @staticmethod
    def rollout_inputs():
        return [
            {"prompt": prompt}
            for prompt in ["math", "math", "math answer", "math answer"]
        ]

    def test_trl_rollout_masks_group_std_and_detached_policies(self):
        trainer = self.trainer
        with patch.object(trainer.model, "generate", side_effect=self.fixed_generation):
            inputs = trainer._generate_and_score_completions(self.rollout_inputs())
        torch.testing.assert_close(
            inputs["prompt_mask"], torch.tensor([[0, 1], [0, 1], [1, 1], [1, 1]])
        )
        torch.testing.assert_close(
            inputs["completion_ids"],
            torch.tensor([[5, 1, 0], [6, 5, 1], [5, 6, 5], [6, 1, 0]]),
        )
        torch.testing.assert_close(
            inputs["completion_mask"],
            torch.tensor([[1, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, 0]]),
        )
        magnitude = 0.5 / (math.sqrt(0.5) + 1e-4)
        torch.testing.assert_close(
            inputs["advantages"], torch.tensor([-magnitude, magnitude, 0.0, 0.0])
        )
        for key in ("advantages", "old_per_token_logps", "ref_per_token_logps"):
            self.assertFalse(inputs[key].requires_grad, key)
            self.assertIsNone(inputs[key].grad_fn, key)
        torch.testing.assert_close(
            inputs["old_per_token_logps"], inputs["ref_per_token_logps"]
        )
        self.assertEqual(
            trainer._metrics["train"]["completions/clipped_ratio"][-1], 0.25
        )

    def test_trl_reuses_old_policy_for_two_updates(self):
        trainer = self.trainer
        with patch.object(
            trainer.model, "generate", side_effect=self.fixed_generation
        ) as generate:
            batches = []
            for step in range(4):
                trainer._step = step
                if step == 2:
                    # Optimizer-like parameter change must not refresh old/ref
                    # log-probabilities before num_iterations is exhausted.
                    with torch.no_grad():
                        for name, parameter in trainer.model.named_parameters():
                            if "lora_B" in name:
                                parameter.uniform_(-0.01, 0.01)
                batches.append(trainer._prepare_inputs(self.rollout_inputs()))
            self.assertEqual(generate.call_count, 1)
            for first, reused in zip(batches[:2], batches[2:]):
                self.assertIs(first, reused)
                self.assertFalse(reused["old_per_token_logps"].requires_grad)
            trainer._step = 4
            trainer._prepare_inputs(self.rollout_inputs())
            self.assertEqual(generate.call_count, 2)

    def test_actual_training_step_accumulation_matches_full_batch(self):
        trainer = self.trainer
        inputs = self.fixed_inputs()
        ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
        mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
        with torch.no_grad():
            inputs["old_per_token_logps"], _ = (
                trainer._get_per_token_logps_and_entropies(
                    trainer.model, ids, mask, logits_to_keep=3
                )
            )
            with trainer.model.disable_adapter():
                inputs["ref_per_token_logps"], _ = (
                    trainer._get_per_token_logps_and_entropies(
                        trainer.model, ids, mask, logits_to_keep=3
                    )
                )
            for name, parameter in trainer.model.named_parameters():
                if "lora_B" in name:
                    parameter.uniform_(-0.01, 0.01)

        trainer.current_gradient_accumulation_steps = 1
        full_loss = trainer.compute_loss(trainer.model, inputs)
        full_loss.backward()
        expected = {
            name: parameter.grad.clone()
            for name, parameter in trainer.model.named_parameters()
            if parameter.requires_grad
        }
        self.assertTrue(
            any(gradient.abs().max().item() > 1e-5 for gradient in expected.values())
        )
        trainer.model.zero_grad()
        trainer.current_gradient_accumulation_steps = 2
        accumulated_loss = 0.0
        # Use actual Trainer/Accelerate backward, so an accidental second GAS
        # normalization is detected; bypass only rollout preparation here.
        with patch.object(trainer, "_prepare_inputs", side_effect=lambda batch: batch):
            for section in (slice(0, 2), slice(2, 4)):
                batch = {key: value[section] for key, value in inputs.items()}
                accumulated_loss += trainer.training_step(
                    trainer.model, batch, None
                ).item()
        self.assertAlmostEqual(accumulated_loss, full_loss.item(), places=7)
        for name, parameter in trainer.model.named_parameters():
            if parameter.requires_grad:
                torch.testing.assert_close(
                    parameter.grad, expected[name], rtol=1e-5, atol=1e-7
                )
            else:
                self.assertIsNone(parameter.grad, name)


if __name__ == "__main__":
    unittest.main()
