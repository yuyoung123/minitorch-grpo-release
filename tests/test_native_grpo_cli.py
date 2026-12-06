"""Exercise persisted CLI cursor, sampling RNG and optimizer continuation."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM


class CLIResume(unittest.TestCase):
    def test_interrupted_matches_uninterrupted_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            torch.manual_seed(71)
            Qwen3ForCausalLM(
                Qwen3Config(
                    vocab_size=9,
                    hidden_size=8,
                    intermediate_size=16,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=4,
                    max_position_embeddings=256,
                    bos_token_id=1,
                    eos_token_id=1,
                    pad_token_id=0,
                )
            ).save_pretrained(base)
            raw = Tokenizer(
                WordLevel(
                    {
                        "<pad>": 0,
                        "<eos>": 1,
                        "<unk>": 2,
                        "math": 3,
                        "one": 4,
                        "two": 5,
                        "####": 6,
                        "0": 7,
                        "1": 8,
                    },
                    unk_token="<unk>",
                )
            )
            raw.pre_tokenizer = Whitespace()
            tok = PreTrainedTokenizerFast(
                tokenizer_object=raw,
                pad_token="<pad>",
                eos_token="<eos>",
                unk_token="<unk>",
            )
            tok.chat_template = "{% for message in messages %}{{ message['content'] + '\n' }}{% endfor %}"
            tok.save_pretrained(base)
            for name, ids in [("train", [0, 1]), ("validation", list(range(2, 14)))]:
                with (root / (name + ".jsonl")).open("w", encoding="utf-8") as stream:
                    for idx in ids:
                        stream.write(
                            json.dumps(
                                {
                                    "id": idx,
                                    "question": "math one two",
                                    "answer": "#### 1",
                                }
                            )
                            + "\n"
                        )
            common = [
                sys.executable,
                "-m",
                "scripts.native_grpo_train",
                "--checkpoint",
                str(base),
                "--data",
                (root / "train.jsonl").as_posix(),
                "--validation",
                (root / "validation.jsonl").as_posix(),
                "--rollouts",
                "2",
                "--group-size",
                "2",
                "--prompts-per-batch",
                "1",
                "--completion-tokens",
                "4",
                "--eval-limit",
                "2",
                "--rank",
                "2",
                "--alpha",
                "4",
                "--warmup-steps",
                "1",
                "--save-every",
                "1",
            ]
            first = root / "first"
            resumed = root / "resumed"
            subprocess.run(
                common + ["--output", str(first)],
                capture_output=True,
                text=True,
                check=True,
            )
            resumed.mkdir()
            for name in [
                "contract.json",
                "environment.json",
                "before.jsonl",
                "checkpoint-00001.npz",
                "metrics-00000.json",
                "rollout-00000.json",
            ]:
                shutil.copyfile(first / name, resumed / name)
            subprocess.run(
                common
                + [
                    "--output",
                    str(resumed),
                    "--resume",
                    str(resumed / "checkpoint-00001.npz"),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            with (
                np.load(first / "checkpoint-00002.npz", allow_pickle=False) as a,
                np.load(resumed / "checkpoint-00002.npz", allow_pickle=False) as b,
            ):
                self.assertEqual(set(a.files), set(b.files))
                for name in a.files:
                    np.testing.assert_array_equal(a[name], b[name], err_msg=name)
            self.assertEqual(
                (first / "after.jsonl").read_bytes(),
                (resumed / "after.jsonl").read_bytes(),
            )

            full = root / "full-evaluation"
            evaluation = [
                sys.executable,
                "-m",
                "scripts.native_grpo_evaluate",
                "--run",
                str(first),
                "--output",
                str(full),
                "--limit",
                "12",
            ]
            subprocess.run(evaluation, capture_output=True, text=True, check=True)
            summary = json.loads((full / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["before"]["n"], 12)
            self.assertEqual(summary["after"]["n"], 12)
            before_resume = (full / "summary.json").read_bytes()
            subprocess.run(
                evaluation + ["--resume"], capture_output=True, text=True, check=True
            )
            self.assertEqual(before_resume, (full / "summary.json").read_bytes())

            reused = root / "reused-baseline-evaluation"
            reused_command = evaluation.copy()
            reused_command[reused_command.index(str(full))] = str(reused)
            subprocess.run(
                reused_command + ["--baseline-from", str(full)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(
                (reused / "before.jsonl").read_bytes(),
                (full / "before.jsonl").read_bytes(),
            )
            self.assertEqual(
                (reused / "after.jsonl").read_bytes(),
                (full / "after.jsonl").read_bytes(),
            )
            self.assertTrue(
                json.loads((reused / "baseline-provenance.json").read_text())[
                    "frozen_model_identity_verified"
                ]
            )

            partial = root / "partial-evaluation"
            partial.mkdir()
            for name in ("contract.json", "preview-provenance.json", "before.jsonl"):
                shutil.copyfile(full / name, partial / name)
            lines = (full / "after.jsonl").read_text(encoding="utf-8").split("\n")
            (partial / "after.jsonl").write_text(
                "\n".join(lines[:7]) + "\n", encoding="utf-8"
            )
            partial_command = evaluation.copy()
            partial_command[partial_command.index(str(full))] = str(partial)
            subprocess.run(
                partial_command + ["--resume"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(
                (partial / "after.jsonl").read_bytes(),
                (full / "after.jsonl").read_bytes(),
            )
            self.assertEqual(
                (partial / "summary.json").read_bytes(),
                (full / "summary.json").read_bytes(),
            )

            rejected = subprocess.run(
                evaluation + ["--resume", "--batch-size", "4"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Evaluation resume contract changed", rejected.stderr)


class PairedSummaryContracts(unittest.TestCase):
    def test_paired_summary_rejects_empty_or_duplicate_ids(self):
        from evaluation.native_grpo import paired_summary

        for rows in ([], [{"id": 1, "correct": True}, {"id": 1, "correct": False}]):
            with self.assertRaises(ValueError):
                paired_summary(rows, rows)
