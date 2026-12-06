"""Offline checks for metadata needed to reproduce the reference semantics."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from trl import GRPOTrainer

from trl_reference.config import Config
from trl_reference.contract import runtime_contract
from trl_reference.run import reset_generation_defaults, training_args


class RuntimeContractTests(unittest.TestCase):
    def make_trainer(self, output):
        backend = Tokenizer(
            WordLevel(
                {"<pad>": 0, "<eos>": 1, "<unk>": 2, "math": 3}, unk_token="<unk>"
            )
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            pad_token="<pad>",
            eos_token="<eos>",
            unk_token="<unk>",
            padding_side="left",
        )
        tokenizer.chat_template = "{{ messages[0]['content'] }}"
        # Deliberately unequal hidden_size and heads*head_dim, as in real Qwen3.
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=8,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                max_position_embeddings=64,
                pad_token_id=0,
                eos_token_id=1,
                tie_word_embeddings=True,
                attn_implementation="eager",
            )
        )
        reset_generation_defaults(model)
        model.config._name_or_path = "offline-contract-qwen3"
        config = Config(
            device="cpu",
            max_steps=2,
            num_generations=2,
            micro_batch_size=1,
            gradient_accumulation_steps=2,
            max_completion_length=4,
        )

        def reward(completions, **kwargs):
            return [0.0] * len(completions)

        trainer = GRPOTrainer(
            model=model,
            args=training_args(config, output),
            processing_class=tokenizer,
            train_dataset=Dataset.from_dict({"prompt": ["math", "math"]}),
            reward_funcs=reward,
            peft_config=LoraConfig(
                r=2,
                lora_alpha=4,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
                lora_dropout=0.0,
            ),
        )
        return config, trainer, tokenizer

    def test_records_resolved_shapes_dtypes_settings_and_sources_without_mutation(self):
        with tempfile.TemporaryDirectory() as output:
            config, trainer, tokenizer = self.make_trainer(output)
            rng_before = torch.get_rng_state().clone()
            contract = runtime_contract(config, trainer, tokenizer)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng_before))
            self.assertIsNone(trainer.optimizer)
            json.dumps(contract, allow_nan=False)
            self.assertEqual(contract["parity"]["status"], "not_verified")
            self.assertFalse(contract["parity"]["contains_tensor_replay"])
            self.assertEqual(contract["model"]["config"]["head_dim"], 16)
            self.assertEqual(contract["model"]["attention_implementation"], "eager")
            self.assertEqual(
                contract["model"]["parameter_numel_by_dtype"]["adapter"],
                {"torch.float32": 160},
            )
            self.assertEqual(len(contract["model"]["trainable_parameters"]), 4)
            module = contract["lora"]["modules"][
                "base_model.model.model.layers.0.self_attn.q_proj"
            ]
            self.assertEqual(module["base_weight_shape"], [32, 16])
            self.assertEqual(module["adapters"]["default"]["A_shape"], [2, 16])
            self.assertEqual(module["adapters"]["default"]["B_shape"], [32, 2])
            self.assertEqual(module["adapters"]["default"]["scaling"], 2.0)
            self.assertEqual(contract["tokenizer"]["model_vocab_size"], 8)
            self.assertEqual(contract["tokenizer"]["length_including_added_tokens"], 4)
            self.assertEqual(
                contract["tokenizer"]["special_token_ids"]["pad_token_id"], 0
            )
            self.assertEqual(
                contract["tokenizer"]["chat_template_sha256"],
                hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
            )
            self.assertEqual(
                contract["tokenizer"]["backend_tokenizer_sha256"],
                hashlib.sha256(
                    tokenizer.backend_tokenizer.to_str().encode()
                ).hexdigest(),
            )
            self.assertEqual(contract["objective"]["settings"]["loss_type"], "grpo")
            self.assertEqual(
                contract["objective"]["pinned_trl_constants"]["group_std_correction"], 1
            )
            self.assertEqual(
                contract["objective"]["pinned_trl_constants"][
                    "advantage_denominator_epsilon"
                ],
                1e-4,
            )
            self.assertTrue(all(contract["objective"]["detached"].values()))
            self.assertEqual(
                contract["precision"]["requested_precision"], config.precision
            )
            self.assertEqual(
                contract["precision"]["requested_attention_implementation"],
                config.attention_implementation,
            )
            self.assertEqual(contract["optimizer"]["settings"]["adam_epsilon"], 1e-8)
            self.assertFalse(contract["optimizer"]["created"])
            self.assertIsNone(contract["precision"]["scaler_class"])
            source = (
                Path(__file__).resolve().parents[1] / "trl_reference" / "contract.py"
            )
            self.assertEqual(
                contract["source_sha256"]["trl_reference/contract.py"],
                hashlib.sha256(source.read_bytes()).hexdigest(),
            )
            trainer.create_optimizer()
            with_optimizer = runtime_contract(config, trainer, tokenizer)["optimizer"]
            self.assertTrue(with_optimizer["created"])
            self.assertEqual(with_optimizer["defaults"]["betas"], [0.9, 0.999])

    def test_generation_reports_transformers_fallback_instead_of_only_trl_arguments(
        self,
    ):
        with tempfile.TemporaryDirectory() as output:
            config, trainer, tokenizer = self.make_trainer(output)
            clean = runtime_contract(config, trainer, tokenizer)["generation"][
                "resolved"
            ]
            self.assertEqual(
                (clean["temperature"], clean["top_p"], clean["top_k"]), (1.0, 1.0, 0)
            )
            self.assertTrue(clean["disable_compile"])
            # This recreates the upstream fallback that reset_generation_defaults prevents.
            trainer.model.get_base_model().generation_config.temperature = 0.6
            fallback = runtime_contract(config, trainer, tokenizer)["generation"]
            self.assertEqual(fallback["requested"]["temperature"], 1.0)
            self.assertEqual(fallback["resolved"]["temperature"], 0.6)
            self.assertEqual(trainer.generation_config.temperature, 1.0)


if __name__ == "__main__":
    unittest.main()
