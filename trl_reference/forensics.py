"""Opt-in backward failure capture. Expensive diagnostics, not a benchmark.

Keep only the current optimizer attempt in host memory; write tensors on failure.
This captures the accumulated backward prefix, not a resumable Trainer checkpoint.
The pinned frozen base checkpoint and run manifests must accompany the capture.
"""

import random
from pathlib import Path

import numpy as np
import torch

from evaluation.artifacts import write_json


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_copy(item) for item in value)
    return value


def rng_state():
    numpy_state = np.random.get_state()
    return {
        "torch": torch.get_rng_state().clone(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
    }


class FailureCapture:
    def __init__(self, output):
        self.output = Path(output)
        self.step = None
        self.payload = None

    def before_forward(self, trainer, model, inputs):
        step = trainer.state.global_step + 1
        if step != self.step:
            self.step = step
            scaler = trainer.accelerator.scaler
            self.payload = {
                "schema_version": 1,
                "optimizer_attempt": step,
                "trainable_parameters_before_update": {
                    name: cpu_copy(p)
                    for name, p in model.named_parameters()
                    if p.requires_grad
                },
                "scaler_before_update": cpu_copy(scaler.state_dict())
                if scaler is not None
                else None,
                "gradient_accumulation_steps": trainer.current_gradient_accumulation_steps,
                "microbatches": [],
                "note": "Backward-prefix capture, not an optimizer/resume checkpoint. "
                "Requires the pinned frozen base and run manifests; CUDA replay need not be bitwise identical.",
            }
        self.payload["microbatches"].append(
            {"inputs": cpu_copy(inputs), "rng_before_forward": rng_state()}
        )

    def fail(self, stage, **details):
        if self.payload is None:
            raise FloatingPointError(
                f"Numerical failure at {stage}; no training batch captured"
            )
        diagnostic = {
            "stage": stage,
            "optimizer_attempt": self.step,
            "microbatch_count": len(self.payload["microbatches"]),
            **details,
        }
        self.payload["failure"] = diagnostic
        path = self.output / "failure_batch.pt"
        temporary = self.output / "failure_batch.tmp"
        torch.save(self.payload, temporary)
        temporary.replace(path)
        write_json(self.output / "failure_batch.json", diagnostic)
        raise FloatingPointError(
            f"Numerical failure at {stage}; backward inputs saved to {path}"
        )

    def after_backward(self, model):
        # Before unscale/clip: names identify affected accumulated parameter
        # gradients, NOT the first faulty internal operator.
        bad = [
            name
            for name, p in model.named_parameters()
            if p.requires_grad
            and p.grad is not None
            and not torch.isfinite(p.grad).all().item()
        ]
        if bad:
            self.fail("backward_before_unscale_and_clip", nonfinite_gradient_names=bad)
