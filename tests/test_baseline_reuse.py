"""A failed training run may supply a complete, contract-matched baseline."""

import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from evaluation.artifacts import write_json, write_jsonl
from trl_reference.config import Config
from trl_reference.evaluation import reuse_baseline


class BaselineReuse(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "source"
        self.output = Path(directory.name) / "output"
        self.source.mkdir()
        self.output.mkdir()
        self.config = Config(precision="fp32", eval_limit=1)
        self.validation = [{"id": 9, "answer": "#### 9"}]
        write_json(self.source / "config.json", asdict(self.config))
        for name in ("data_manifest.json", "protocol.json", "selected_ids.json"):
            for root in (self.source, self.output):
                write_json(root / name, {"same_contract": True})
        for root in (self.source, self.output):
            write_json(
                root / "local_model_snapshot.json",
                {
                    "sha256": {"model.safetensors": "fixed-model-bytes"},
                    "expected_revision": "fixed",
                },
            )
        self.rows = [
            {
                "id": 9,
                "gold": "9",
                "completion": "#### 9",
                "valid": True,
                "correct": True,
            }
        ]
        write_jsonl(self.source / "baseline_predictions.jsonl", self.rows)
        write_json(
            self.source / "baseline_metrics.json",
            {
                "n": 1,
                "max_completion_length": self.config.max_completion_length,
                "decoding": "greedy",
                "accuracy": 1.0,
                "validity": 1.0,
            },
        )

    def test_exact_copy_with_provenance(self):
        result = reuse_baseline(self.source, self.output, self.validation, self.config)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(
            (self.source / "baseline_predictions.jsonl").read_bytes(),
            (self.output / "baseline_predictions.jsonl").read_bytes(),
        )
        self.assertTrue(
            json.loads((self.output / "baseline_reuse.json").read_text())[
                "contracts_verified"
            ]
        )

    def test_same_frozen_baseline_can_be_reused_for_another_training_seed(self):
        target = replace(self.config, seed=71)
        self.assertEqual(
            reuse_baseline(self.source, self.output, self.validation, target)[
                "accuracy"
            ],
            1.0,
        )
        proof = json.loads((self.output / "baseline_reuse.json").read_text())
        self.assertEqual(proof["source_training_seed"], 42)
        self.assertEqual(proof["target_training_seed"], 71)

    def test_wrong_model_bytes_rejected(self):
        write_json(
            self.output / "local_model_snapshot.json",
            {
                "sha256": {"model.safetensors": "different"},
                "expected_revision": "fixed",
            },
        )
        with self.assertRaisesRegex(ValueError, "snapshot differs"):
            reuse_baseline(self.source, self.output, self.validation, self.config)
        self.assertFalse((self.output / "baseline_predictions.jsonl").exists())

    def test_incomplete_baseline_rejected(self):
        write_jsonl(self.source / "baseline_predictions.jsonl", [])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            reuse_baseline(self.source, self.output, self.validation, self.config)

    def test_tampered_score_rejected(self):
        self.rows[0]["correct"] = False
        write_jsonl(self.source / "baseline_predictions.jsonl", self.rows)
        with self.assertRaisesRegex(ValueError, "strict scores differ"):
            reuse_baseline(self.source, self.output, self.validation, self.config)
