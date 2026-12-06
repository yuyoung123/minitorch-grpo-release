"""Synchronous FP32 MiniTorch GPU trainer; host RNG, rewards and checkpoints."""

import hashlib
import time
from dataclasses import asdict, dataclass

import numpy as np

from .cupy_ops import array_api, storage_array
from .grpo import (
    advantages,
    objective,
    sample_groups,
    selected_logps,
    validate_objective_settings,
)
from .grpo_checkpoint import load_checkpoint, save_checkpoint
from .lora import LoRAAdamW
from .model_state import frozen
from .tensor import Tensor


@dataclass(frozen=True)
class _PolicyBatch:
    ids: np.ndarray
    attention: np.ndarray
    start: int
    mask: np.ndarray
    advantages: np.ndarray
    old_logps: Tensor
    reference_logps: Tensor


def _validate_update_settings(iterations, micro_batch_size):
    if (
        type(iterations) is not int
        or iterations < 1
        or type(micro_batch_size) is not int
        or micro_batch_size < 1
    ):
        raise ValueError("Positive iterations and microbatch size required")


def _validate_rollout(ids, attention, mask):
    ids, attention, mask = (
        np.asarray(ids),
        np.asarray(attention),
        np.asarray(mask, np.float32),
    )
    if (
        ids.ndim != 2
        or not len(ids)
        or ids.shape[1] < 2
        or attention.shape != ids.shape
        or mask.shape != (len(ids), ids.shape[1] - 1)
        or not np.isin(attention, [0, 1]).all()
        or not np.isin(mask, [0, 1]).all()
        or not (attention[:, 0] == 1).all()
        or (np.diff(attention.astype(np.int8), axis=1) > 0).any()
        or not (mask.sum(1) > 0).all()
        or (mask > attention[:, 1:]).any()
    ):
        raise ValueError(
            "Expected right-padded IDs/attention and nonempty valid completion masks"
        )
    return ids, attention, mask


class GRPOTrainer:
    def __init__(
        self,
        model,
        reward=None,
        seed=42,
        lr=1e-3,
        beta=0.04,
        epsilon=0.2,
        max_grad_norm=1.0,
    ):
        validate_objective_settings(beta, epsilon)
        if reward is not None and not callable(reward):
            raise ValueError("Reward must be callable or None")
        self.model, self.reward = model, reward
        self.parameters = {
            n: p for n, p in model.named_parameters() if p.value.requires_grad()
        }
        if not self.parameters or any(".lora_" not in n for n in self.parameters):
            raise ValueError(
                "Only LoRA A/B may be trainable; the reference is the frozen base"
            )
        if not np.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("Positive finite gradient limit required")
        self.optimizer = LoRAAdamW(self.parameters, lr=lr)
        self.rng = np.random.default_rng(seed)
        self.beta, self.epsilon, self.max_grad_norm = beta, epsilon, max_grad_norm
        self.step = 0
        self.lr_schedule = None
        self.last_rollout = None
        self.timings = None

    def train_batch(
        self,
        prompts,
        group_size=4,
        max_new_tokens=512,
        iterations=2,
        micro_batch_size=1,
    ):
        _validate_update_settings(iterations, micro_batch_size)
        if self.reward is None:
            raise ValueError("A reward function is required for sampling")
        started = time.perf_counter()
        ids, attention, mask, completions = sample_groups(
            self.model, prompts, group_size, max_new_tokens, self.rng
        )
        rewards = np.asarray(self.reward(completions), np.float32)
        rollout_seconds = time.perf_counter() - started
        metrics = self.update_rollout(
            ids, attention, mask, rewards, group_size, iterations, micro_batch_size
        )
        self.timings = {
            "rollout_seconds": rollout_seconds,
            "total_seconds": time.perf_counter() - started,
        }
        return metrics

    def update_rollout(
        self,
        ids,
        attention,
        mask,
        rewards,
        group_size,
        iterations=2,
        micro_batch_size=1,
    ):
        _validate_update_settings(iterations, micro_batch_size)
        ids, attention, mask = _validate_rollout(ids, attention, mask)
        rewards = np.asarray(rewards, np.float32)
        if rewards.shape != (len(ids),):
            raise ValueError("One reward per completion required")
        adv = advantages(rewards, group_size)
        self.last_rollout = {
            "ids": ids.tolist(),
            "attention": attention.tolist(),
            "completion_mask": mask.tolist(),
            "rewards": rewards.tolist(),
            "advantages": adv.tolist(),
        }
        chunks = self._prepare_policy_batches(
            ids, attention, mask, adv, micro_batch_size
        )
        tokens = int(mask.sum())
        metrics = []
        for _ in range(iterations):
            if self.lr_schedule is not None:
                self.optimizer.lr = self.lr_schedule(self.step)
            self.optimizer.zero_grad()
            totals = self._accumulate_gradients(chunks, len(ids))
            norm = self._clip_gradients()
            self.optimizer.step()
            self.step += 1
            metrics.append(
                {
                    "step": self.step,
                    "loss": totals["loss"],
                    "reward": float(rewards.mean()),
                    "reward_std": float(rewards.std()),
                    "kl": totals["kl"] / tokens,
                    "grad_norm": norm,
                    "clip_fraction": totals["clipped"] / tokens,
                    "completion_tokens": tokens,
                    "sampled_negative_logp": totals["negative_logp"] / tokens,
                    "zero_advantage_fraction": float(np.mean(adv == 0)),
                    "lr": self.optimizer.lr,
                }
            )
        return metrics

    def _prepare_policy_batches(self, ids, attention, mask, adv, micro_batch_size):
        chunks = []
        for begin in range(0, len(ids), micro_batch_size):
            end = min(begin + micro_batch_size, len(ids))
            width = int(np.max(attention[begin:end].sum(1)))
            start = int(np.flatnonzero(mask[begin:end].any(axis=0))[0])
            x, att = ids[begin:end, :width], attention[begin:end, :width]
            with frozen(self.model):
                old = selected_logps(self.model, x, att, start=start).detach()
            with frozen(self.model, disable_adapter=True):
                ref = selected_logps(self.model, x, att, start=start).detach()
            chunks.append(
                _PolicyBatch(
                    x,
                    att,
                    start,
                    mask[begin:end, start : width - 1],
                    adv[begin:end],
                    old,
                    ref,
                )
            )
        return chunks

    def _accumulate_gradients(self, chunks, completion_count):
        totals = {"loss": 0.0, "kl": 0.0, "clipped": 0.0, "negative_logp": 0.0}
        for chunk in chunks:
            current = selected_logps(
                self.model, chunk.ids, chunk.attention, start=chunk.start
            )
            loss, kl = objective(
                current,
                chunk.old_logps,
                chunk.reference_logps,
                chunk.advantages,
                chunk.mask,
                self.beta,
                self.epsilon,
            )
            weighted = loss * (len(chunk.ids) / completion_count)
            part = weighted.item()
            if not np.isfinite(part):
                raise FloatingPointError("Nonfinite loss")
            totals["loss"] += part
            weighted.backward()
            cur = current.to_numpy()
            ratio = np.exp(cur - chunk.old_logps.to_numpy())
            clipped = ((ratio < 1 - self.epsilon) & (chunk.advantages[:, None] < 0)) | (
                (ratio > 1 + self.epsilon) & (chunk.advantages[:, None] > 0)
            )
            totals["kl"] += float((kl.to_numpy() * chunk.mask).sum())
            totals["clipped"] += float((clipped * chunk.mask).sum())
            totals["negative_logp"] += float((-cur * chunk.mask).sum())
            # Release each autograd graph before the next completion.
            del current, loss, kl, weighted
        return totals

    def _clip_gradients(self):
        cp = array_api()
        grads = [
            p.value.grad for p in self.parameters.values() if p.value.grad is not None
        ]
        norm = float(
            cp.sqrt(
                sum(cp.sum(storage_array(g).astype(cp.float64) ** 2) for g in grads)
            )
        )
        if not np.isfinite(norm):
            raise FloatingPointError("Nonfinite gradient")
        scale = min(1.0, self.max_grad_norm / (norm + 1e-6))
        for p in self.parameters.values():
            if p.value.grad is not None:
                p.value.grad = (p.value.grad * scale).detach()
        return norm

    def model_identity(self):
        """Fingerprint the frozen base/configuration and adapter layout."""
        digest = hashlib.sha256()
        for name, p in self.model.named_parameters():
            if name not in self.parameters:
                digest.update(name.encode())
                digest.update(p.value.to_numpy().tobytes())
        return {
            "config": asdict(self.model.config),
            "frozen_sha256": digest.hexdigest(),
            "adapter_scales": self._adapter_scales(),
        }

    def _adapter_scales(self):
        from .lora import LoRALinear

        result = {}

        def walk(m, prefix=""):
            if isinstance(m, LoRALinear):
                result[prefix] = m.scaling
            for n, child in m._modules.items():
                walk(child, prefix + "." + n)

        walk(self.model)
        return result

    def save(self, path, run_state=None):
        save_checkpoint(self, path, run_state)

    def load(self, path):
        return load_checkpoint(self, path)
