"""Synchronized, nested phase timings. Instrumentation changes throughput."""

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import TrainerCallback
from trl import GRPOTrainer


class Recorder:
    def __init__(self, output, device, enabled, warmup):
        self.path = Path(output) / "profile.jsonl"
        self.device, self.enabled, self.warmup = device, enabled, warmup
        self.step = 0

    def sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def write(self, row):
        with self.path.open("a") as f:
            f.write(
                json.dumps(
                    {"step": self.step, "warmup": self.step < self.warmup, **row}
                )
                + "\n"
            )

    @contextmanager
    def measure(self, stage, **extra):
        if not self.enabled:
            yield
            return
        self.sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self.sync()
            self.write(
                {"stage": stage, "seconds": time.perf_counter() - start, **extra}
            )


class RunCallback(TrainerCallback):
    def __init__(self, output, recorder):
        self.output, self.recorder = Path(output), recorder
        self.last_optimizer_event = None
        self.scale_before = None

    @staticmethod
    def parameter_health(model, include_gradients=False):
        bad_parameters, bad_gradients = [], []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if not torch.isfinite(parameter.detach()).all().item():
                bad_parameters.append(name)
            if include_gradients and parameter.grad is not None:
                if not torch.isfinite(parameter.grad.detach()).all().item():
                    bad_gradients.append(name)
        return {
            "nonfinite_parameter_names": bad_parameters,
            "nonfinite_post_clip_gradient_names": bad_gradients,
        }

    def on_pre_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
        # Trainer has already unscaled and clipped gradients at this point.
        scaler = getattr(optimizer, "scaler", None)
        self.scale_before = scaler.get_scale() if scaler is not None else None

    def on_optimizer_step(
        self, args, state, control, optimizer=None, model=None, **kwargs
    ):
        # Accelerate has called scaler.step/update; gradients are not cleared yet.
        scaler = getattr(optimizer, "scaler", None)
        skipped = bool(getattr(optimizer, "step_was_skipped", False))
        row = {
            "event": "optimizer_step",
            "step": state.global_step + 1,
            "amp_enabled": scaler is not None,
            "optimizer_step_skipped": skipped,
            "scale_before": self.scale_before,
            "scale_after": scaler.get_scale() if scaler is not None else None,
            "parameter_health_checked": skipped,
        }
        if skipped:
            row.update(self.parameter_health(model, include_gradients=True))
        self.last_optimizer_event = row
        with (self.output / "numerics.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")

    def on_step_begin(self, args, state, control, **kwargs):
        self.recorder.step = state.global_step
        self.recorder.sync()
        if self.recorder.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        self.recorder.sync()
        row = {"stage": "iteration", "seconds": time.perf_counter() - self.started}
        if self.recorder.device == "cuda":
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        self.recorder.write(row)

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        invalid = {
            key: str(value)
            for key, value in logs.items()
            if isinstance(value, (int, float)) and not math.isfinite(value)
        }
        if invalid:
            # Preserve the offending metrics and AMP outcome before failing.
            # JSON null plus the explicit string avoids nonstandard JSON NaN.
            diagnostic = {
                "event": "nonfinite_metric",
                "step": state.global_step,
                "nonfinite_metrics": invalid,
                "metrics": {k: None if k in invalid else v for k, v in logs.items()},
                "last_optimizer_event": self.last_optimizer_event,
                **self.parameter_health(kwargs["model"]),
            }
            (self.output / "numerics_failure.json").write_text(
                json.dumps(diagnostic, indent=2, allow_nan=False) + "\n"
            )
            raise FloatingPointError(
                f"Non-finite metrics {invalid}; diagnostic saved to {self.output / 'numerics_failure.json'}"
            )
        with (self.output / "metrics.jsonl").open("a") as f:
            f.write(
                json.dumps({"step": state.global_step, **logs}, allow_nan=False) + "\n"
            )


class ProfiledGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, recorder, capture_failure=False, **kwargs):
        self.recorder = recorder
        super().__init__(*args, **kwargs)
        from .forensics import FailureCapture

        self.failure_capture = (
            FailureCapture(self.args.output_dir) if capture_failure else None
        )
        backward = self.accelerator.backward

        def measured_backward(*args, **kwargs):
            with self.recorder.measure("backward"):
                result = backward(*args, **kwargs)
            if self.failure_capture is not None:
                self.failure_capture.after_backward(self.model)
            return result

        self.accelerator.backward = measured_backward
        if self.failure_capture is not None:
            clip = self.accelerator.clip_grad_norm_

            def checked_clip(*args, **kwargs):
                norm = clip(*args, **kwargs)
                if not torch.isfinite(torch.as_tensor(norm)).all().item():
                    self.failure_capture.fail(
                        "gradient_norm_after_unscale", grad_norm=str(norm)
                    )
                return norm

            self.accelerator.clip_grad_norm_ = checked_clip

    def create_optimizer(self):
        result = super().create_optimizer()
        if self.recorder.enabled and not getattr(self, "_optimizer_profiled", False):

            def pre(*args):
                self._optimizer_timer = self.recorder.measure("optimizer")
                self._optimizer_timer.__enter__()

            def post(*args):
                self._optimizer_timer.__exit__(None, None, None)

            self.optimizer.register_step_pre_hook(pre)
            self.optimizer.register_step_post_hook(post)
            self._optimizer_profiled = True
        return result

    def _generate_single_turn(self, *args, **kwargs):
        with self.recorder.measure("rollout"):
            result = super()._generate_single_turn(*args, **kwargs)
        self.recorder.write(
            {"stage": "rollout_tokens", "tokens": sum(map(len, result[1]))}
        )
        return result

    def _calculate_rewards(self, *args, **kwargs):
        with self.recorder.measure("reward"):
            return super()._calculate_rewards(*args, **kwargs)

    def _get_per_token_logps_and_entropies(self, *args, **kwargs):
        stage = (
            "policy_forward" if torch.is_grad_enabled() else "old_or_reference_logprobs"
        )
        with self.recorder.measure(stage):
            result = super()._get_per_token_logps_and_entropies(*args, **kwargs)
        if (
            stage == "policy_forward"
            and self.failure_capture is not None
            and self.failure_capture.payload is not None
        ):
            from .forensics import cpu_copy

            self.failure_capture.payload["microbatches"][-1][
                "current_per_token_logps"
            ] = cpu_copy(result[0])
        return result

    def compute_loss(self, model, inputs, *args, **kwargs):
        if self.failure_capture is not None and model.training:
            self.failure_capture.before_forward(self, model, inputs)
        self.recorder.write(
            {"stage": "update_tokens", "tokens": int(inputs["completion_mask"].sum())}
        )
        with self.recorder.measure("forward_and_loss"):
            loss = super().compute_loss(model, inputs, *args, **kwargs)
        if not torch.isfinite(loss):
            if self.failure_capture is not None:
                self.failure_capture.fail("forward_loss", loss=str(loss.detach()))
            raise FloatingPointError("Non-finite GRPO loss")
        return loss
