"""Offline checks for shared GSM8K scoring, data splits and artifact helpers."""

import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from evaluation.artifacts import read_jsonl, write_jsonl
from evaluation.gsm8k_protocol import accuracy_reward, parse_answer, split_ids
from trl_reference.config import Config


class CoreTests(unittest.TestCase):
    def test_numeric_equivalence(self):
        self.assertEqual(parse_answer("Work: 10 + 2\n#### +1,200.00"), Decimal(1200))
        self.assertEqual(
            accuracy_reward(["#### -0.50", "#### 1,200"], ["#### -.5", "#### 1200.0"]),
            [1.0, 1.0],
        )

    def test_reject_incidental_or_ambiguous_answers(self):
        for text in (
            "The answer is 42",
            "#### 42 or 43",
            "#### 42\nActually, 43",
            "#### 4,2",
            "#### NaN",
            "#### 1/2",
            "#### 12 dollars",
            "",
        ):
            with self.subTest(text=text):
                self.assertIsNone(parse_answer(text))

    def test_chat_completion_and_zero_reward(self):
        self.assertEqual(
            accuracy_reward(
                [[{"role": "assistant", "content": "#### 4"}], "bad"],
                ["#### 4", "#### 4"],
            ),
            [1.0, 0.0],
        )
        with self.assertRaises(ValueError):
            accuracy_reward(["#### 4"], ["invalid gold"])

    def test_split_no_leakage(self):
        a, b = split_ids(7473, 256, 11868)
        self.assertEqual((a, b), split_ids(7473, 256, 11868))
        self.assertFalse(set(a) & set(b))
        self.assertEqual(len(set(a) | set(b)), 7473)

    def test_jsonl_unicode_separators(self):
        rows = [{"question": "hello\u2028there\u0085world\nnext"}, {"id": 2}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.jsonl"
            write_jsonl(path, rows)
            self.assertEqual(read_jsonl(path), rows)

    def test_invalid_grpo_group_batch(self):
        with self.assertRaises(ValueError):
            Config(num_generations=3).validate()
        with self.assertRaises(ValueError):
            Config(num_generations=1).validate()
        self.assertEqual(Config().validate().prompt_batch_size, 1)


if __name__ == "__main__":
    unittest.main()
