"""Run the fixed-rollout GPU milestone and save an auditable TRL comparison."""

import argparse
import importlib.metadata
import json
import unittest
from pathlib import Path

from evaluation.artifacts import file_hash
from tests.test_native_grpo import NativeModelTrajectoryParity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    criteria = {
        "loss_absolute_tolerance": 1e-5,
        "raw_and_clipped_gradients": {"atol": 3e-6, "rtol": 3e-4},
        "raw_gradient_norm_absolute_tolerance": 1e-4,
        "parameters": {"atol": 3e-6, "rtol": 3e-5},
        "adamw_moments": {"atol": 3e-7, "rtol": 3e-4},
        "checks": "All tensor entries checked after each of two nonzero-lr updates.",
        "fixed_rollout": {
            "ids": [[3, 4, 5, 6], [3, 4, 7, 8], [9, 3, 4, 5], [9, 3, 8, 7]],
            "prompt_length": 2,
            "rewards": [0, 1, 1, 0],
            "group_size": 2,
        },
        "scope": "Two-layer Qwen3 (hidden16, vocab37), q/v LoRA rank2 alpha4; "
        "MiniTorch GPU recomputation vs HF/PEFT CPU, actual TRL compute_loss; "
        "identical base and initial A/B weights, AdamW lr0.0005, clip1, beta0.04.",
    }
    (output / "criteria.json").write_text(json.dumps(criteria, indent=2))
    case = NativeModelTrajectoryParity("test_two_updates_match_hf_peft_and_torch_adamw")
    with (output / "unittest.txt").open("w") as log:
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(
            unittest.TestSuite([case])
        )
    report = {
        "passed": result.wasSuccessful(),
        "steps": getattr(case, "alignment_summary", []),
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("torch", "trl", "peft", "transformers")
        },
        "source_sha256": {
            p: file_hash(p)
            for p in (
                "tests/test_native_grpo.py",
                "tests/test_objective.py",
                "minitorch/grpo_training.py",
                "minitorch/lora.py",
                "scripts/grpo_tiny_milestone.py",
            )
        },
    }
    (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
