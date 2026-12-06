"""Controlled replay streaming, aggregation, and cache lifecycle contracts."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.replay_metrics import ErrorSummary, learning_rate
from minitorch.grpo_training import GRPOTrainer
from scripts.grpo_controlled_replay import NativeRecorder
from tests.test_native_grpo import tiny


class ReplayMetrics(unittest.TestCase):
    def test_global_errors_are_element_weighted_not_tensor_averages(self):
        stats = ErrorSummary({"atol": 0.0, "rtol": 0.0})
        stats.add("small", np.array([2.0]), np.array([1.0]))
        stats.add("large", np.ones(9), np.ones(9))
        result = stats.result()
        self.assertAlmostEqual(result["rms_error"], np.sqrt(0.1))
        self.assertAlmostEqual(result["relative_l2"], 1 / np.sqrt(10))
        self.assertEqual(result["failed_elements"], 1)
        self.assertEqual(result["worst"][0]["tensor"], "small")

    def test_zero_gradient_and_nonfinite_cases(self):
        stats = ErrorSummary({"atol": 0.0, "rtol": 0.0})
        stats.add("zero", np.zeros(3), np.zeros(3))
        self.assertEqual(stats.result()["cosine"], 1.0)
        self.assertEqual(stats.result()["relative_l2"], 0.0)
        with self.assertRaises(FloatingPointError):
            stats.add("bad", np.array([np.nan]), np.array([0.0]))

    def test_schedule_preserves_initial_zero_and_constant_stress(self):
        self.assertEqual(learning_rate(0, 5e-6, 25), 0.0)
        self.assertAlmostEqual(learning_rate(19, 5e-6, 25), 3.8e-6)
        self.assertEqual(learning_rate(25, 5e-6, 25), 5e-6)
        self.assertEqual(learning_rate(0, 5e-6, 0), 5e-6)
        with self.assertRaises(ValueError):
            learning_rate(-1, 5e-6, 25)


class ReplayRecorder(unittest.TestCase):
    def test_two_batches_persist_individual_steps_and_refresh_caches(self):
        data = {
            "ids": [[2, 3, 4], [2, 3, 5], [3, 2, 4], [3, 2, 5]],
            "attention": [[1, 1, 1]] * 4,
            "completion_mask": [[0, 1]] * 4,
            "rewards": [0.0, 1.0, 1.0, 0.0],
        }
        trainer = GRPOTrainer(tiny(), lr=5e-4)
        original = trainer.optimizer.step
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with NativeRecorder(trainer, folder, data, [0, 2]) as recorder:
                for batch in range(2):
                    recorder.rollout = batch
                    trainer.update_rollout(
                        np.asarray(data["ids"]),
                        np.asarray(data["attention"]),
                        np.asarray(data["completion_mask"]),
                        data["rewards"],
                        2,
                        iterations=2,
                    )
            self.assertEqual(trainer.step, 4)
            self.assertEqual(trainer.optimizer.step, original)
            with (
                np.load(folder / "step-001.npz") as first,
                np.load(folder / "step-004.npz") as last,
            ):
                self.assertEqual(sum(k.startswith("current:") for k in first.files), 4)
                self.assertIn("probe:2", first.files)
                names = [k for k in first.files if k.startswith("parameter:")]
                self.assertTrue(any(np.any(first[n] != last[n]) for n in names))
            with (
                np.load(folder / "cache-000.npz") as first,
                np.load(folder / "cache-001.npz") as last,
            ):
                self.assertTrue(
                    any(
                        np.any(first[k] != last[k])
                        for k in first.files
                        if k.startswith("old:")
                    )
                )
                for key in first.files:
                    if key.startswith("ref:"):
                        np.testing.assert_array_equal(first[key], last[key])
