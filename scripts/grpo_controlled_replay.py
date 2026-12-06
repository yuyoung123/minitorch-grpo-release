"""Replay common archived batches through MiniTorch and actual TRL in FP32."""

import argparse
import gc
import json
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from datasets import Dataset
from peft import get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOTrainer as TRLTrainer

import minitorch.grpo_training as native_training
from evaluation.artifacts import file_hash
from evaluation.replay_metrics import (
    FUNCTIONAL_LIMITS,
    STRICT_TOLERANCES,
    ErrorSummary,
    functional_checks,
    learning_rate,
)
from minitorch import Qwen3ForCausalLM
from minitorch.cupy_ops import array_api
from minitorch.grpo import selected_logps
from minitorch.lora import initialize_lora
from minitorch.model_state import frozen
from trl_reference.config import Config
from trl_reference.native_adapter import restore_initial_adapter
from trl_reference.run import (
    environment,
    lora_config,
    reset_generation_defaults,
    training_args,
)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def save_arrays(path, arrays):
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def row_inputs(data, row):
    ids, attention, mask = (
        np.asarray(data[k]) for k in ("ids", "attention", "completion_mask")
    )
    width = int(attention[row].sum())
    start = int(np.flatnonzero(mask[row])[0])
    return (
        ids[row : row + 1, :width],
        attention[row : row + 1, :width],
        start,
        mask[row : row + 1, start : width - 1],
    )


class NativeRecorder:
    """Observe existing trainer boundaries; persist one step at a time on disk."""

    def __init__(self, trainer, artifacts, probes, probe_rows):
        self.trainer, self.artifacts = trainer, artifacts
        self.probes, self.probe_rows = probes, probe_rows
        self.rollout = 0
        self.pending = {}
        self.current = []
        self.hashes = {}

    def prepare(self, *args):
        batches = self.original_prepare(*args)
        arrays = {}
        for row, batch in enumerate(batches):
            arrays[f"old:{row}"] = batch.old_logps.to_numpy().copy()
            arrays[f"ref:{row}"] = batch.reference_logps.to_numpy().copy()
            arrays[f"advantage:{row}"] = batch.advantages.copy()
        path = self.artifacts / f"cache-{self.rollout:03}.npz"
        save_arrays(path, arrays)
        self.hashes[path.name] = file_hash(path)
        return batches

    def logps(self, *args, **kwargs):
        value = selected_logps(*args, **kwargs)
        if value.requires_grad():
            self.current.append(value.to_numpy().copy())
        return value

    def clip(self):
        for name, parameter in self.trainer.parameters.items():
            self.pending["raw:" + name] = parameter.value.grad.to_numpy().copy()
        norm = self.original_clip()
        for name, parameter in self.trainer.parameters.items():
            self.pending["clipped:" + name] = parameter.value.grad.to_numpy().copy()
        return norm

    def step(self):
        self.original_step()
        index = self.trainer.step + 1
        if len(self.current) != len(self.probes["ids"]):
            # All recorded batches have the same completion cardinality.
            raise AssertionError("Current-policy logprob capture count differs")
        for row, value in enumerate(self.current):
            self.pending[f"current:{row}"] = value
        for name, parameter in self.trainer.parameters.items():
            self.pending["parameter:" + name] = parameter.value.to_numpy().copy()
            state = self.trainer.optimizer.states[name]
            if state["step"] != index:
                raise AssertionError("Native optimizer step mismatch")
            for key in ("exp_avg", "exp_avg_sq"):
                self.pending[key + ":" + name] = state[key].to_numpy().copy()
        with frozen(self.trainer.model):
            for row in self.probe_rows:
                ids, attention, start, _ = row_inputs(self.probes, row)
                self.pending[f"probe:{row}"] = (
                    selected_logps(self.trainer.model, ids, attention, start=start)
                    .to_numpy()
                    .copy()
                )
        path = self.artifacts / f"step-{index:03}.npz"
        save_arrays(path, self.pending)
        self.hashes[path.name] = file_hash(path)
        self.pending, self.current = {}, []

    def __enter__(self):
        trainer = self.trainer
        self.original_prepare = trainer._prepare_policy_batches
        self.original_clip = trainer._clip_gradients
        self.original_step = trainer.optimizer.step
        trainer._prepare_policy_batches = self.prepare
        trainer._clip_gradients = self.clip
        trainer.optimizer.step = self.step
        self.logp_patch = patch.object(native_training, "selected_logps", self.logps)
        self.logp_patch.start()
        return self

    def __exit__(self, *exc):
        self.logp_patch.stop()
        self.trainer._prepare_policy_batches = self.original_prepare
        self.trainer._clip_gradients = self.original_clip
        self.trainer.optimizer.step = self.original_step


def native_pass(run, settings, rollouts, artifacts, output, lr, warmup):
    model = Qwen3ForCausalLM.from_pretrained(settings["checkpoint"])
    initialize_lora(
        model, rank=settings["rank"], alpha=settings["alpha"], seed=settings["seed"]
    )
    model.model.gradient_checkpointing = True
    trainer = native_training.GRPOTrainer(model)
    trainer.load(run / "checkpoint-00000.npz")
    trainer.lr_schedule = lambda step: learning_rate(step, lr, warmup)
    metrics = []
    with NativeRecorder(
        trainer, artifacts, rollouts[0], [0, settings["group_size"]]
    ) as recorder:
        for index, data in enumerate(rollouts):
            recorder.rollout = index
            metrics.extend(
                trainer.update_rollout(
                    np.asarray(data["ids"]),
                    np.asarray(data["attention"]),
                    np.asarray(data["completion_mask"], np.float32),
                    np.asarray(data["rewards"]),
                    settings["group_size"],
                    iterations=2,
                    micro_batch_size=1,
                )
            )
            write(output / "native-metrics.json", metrics)
            print(f"Native completed {trainer.step} updates", flush=True)
        hashes = dict(recorder.hashes)
    write(
        output / "native-artifacts.json",
        {"path": str(artifacts.resolve()), "sha256": hashes},
    )
    return metrics


def torch_row(data, row, device):
    ids, attention, start, mask = row_inputs(data, row)
    x = torch.tensor(ids, device=device)
    att = torch.tensor(attention, device=device)
    return x, att, start, torch.tensor(mask, device=device)


def record_comparison(native, summaries, kind, tensors, tolerance=None):
    summary = ErrorSummary(STRICT_TOLERANCES[tolerance or kind])
    for name, expected in tensors:
        summary.add(name, native[kind + ":" + name], expected)
    summaries[kind] = summary.result()


def reference_batches(trl, data, group_size, cache_path):
    rewards = torch.tensor(data["rewards"], dtype=torch.float32, device="cuda").reshape(
        -1, group_size
    )
    adv = (
        (rewards - rewards.mean(1, keepdim=True))
        / (rewards.std(1, correction=1, keepdim=True) + 1e-4)
    ).flatten()
    batches = []
    stats = {
        key: ErrorSummary(STRICT_TOLERANCES["logps" if key != "advantage" else key])
        for key in ("old", "ref", "advantage")
    }
    with np.load(cache_path, allow_pickle=False) as native:
        for row in range(len(data["ids"])):
            x, att, start, mask = torch_row(data, row, "cuda")
            count = x.shape[1] - start - 1
            with torch.no_grad():
                old, _ = trl._get_per_token_logps_and_entropies(
                    trl.model, x, att, count
                )
                with trl.model.disable_adapter():
                    ref, _ = trl._get_per_token_logps_and_entropies(
                        trl.model, x, att, count
                    )
            for key, value in (
                ("old", old),
                ("ref", ref),
                ("advantage", adv[row : row + 1]),
            ):
                stats[key].add(str(row), native[f"{key}:{row}"], value.cpu().numpy())
            batches.append(
                {
                    "prompt_ids": x[:, : start + 1],
                    "prompt_mask": att[:, : start + 1],
                    "completion_ids": x[:, start + 1 :],
                    "completion_mask": mask,
                    "advantages": adv[row : row + 1],
                    "old_per_token_logps": old,
                    "ref_per_token_logps": ref,
                }
            )
    return batches, {key: value.result() for key, value in stats.items()}


def reference_pass(
    run, settings, rollouts, artifacts, output, native_metrics, lr, warmup
):
    alpha = settings["alpha"]
    if type(alpha) not in (int, float) or alpha <= 0 or alpha != int(alpha):
        raise ValueError("TRL replay requires a positive integral LoRA alpha")
    cfg = Config(
        device="cuda",
        precision="fp32",
        attention_implementation="eager",
        num_generations=settings["group_size"],
        micro_batch_size=1,
        gradient_accumulation_steps=len(rollouts[0]["ids"]),
        num_iterations=2,
        max_completion_length=settings["completion_tokens"],
        lora_rank=settings["rank"],
        lora_alpha=int(alpha),
    )
    model = AutoModelForCausalLM.from_pretrained(
        settings["checkpoint"],
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    reset_generation_defaults(model)
    model = get_peft_model(model, lora_config(cfg))
    imported = restore_initial_adapter(model, run / "checkpoint-00000.npz")
    tokenizer = AutoTokenizer.from_pretrained(
        settings["checkpoint"], local_files_only=True
    )
    trl = TRLTrainer(
        model=model,
        args=training_args(cfg, str(output / "trainer")),
        processing_class=tokenizer,
        reward_funcs=lambda completions, **kw: [0.0] * len(completions),
        train_dataset=Dataset.from_dict(
            {"prompt": ["unused"] * settings["prompts_per_batch"]}
        ),
    )
    trl.current_gradient_accumulation_steps = 1
    model = trl.model
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    parameters = {
        n.removeprefix("base_model.model.").removesuffix(".default.weight"): p
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    optimizer = torch.optim.AdamW(
        parameters.values(), lr=lr, weight_decay=0.0, foreach=False, fused=False
    )
    with np.load(run / "checkpoint-00000.npz", allow_pickle=False) as archive:
        initial = {name: archive["parameter:" + name].copy() for name in parameters}
    original_logps = trl._get_per_token_logps_and_entropies
    currents = []

    def capture_logps(*args, **kwargs):
        result = original_logps(*args, **kwargs)
        if torch.is_grad_enabled():
            currents.append(result[0].detach().cpu().numpy().copy())
        return result

    trl._get_per_token_logps_and_entropies = capture_logps
    reports = []
    for rollout_index, data in enumerate(rollouts):
        batches, caches = reference_batches(
            trl,
            data,
            settings["group_size"],
            artifacts / f"cache-{rollout_index:03}.npz",
        )
        for reuse in range(2):
            index = 2 * rollout_index + reuse
            optimizer.param_groups[0]["lr"] = learning_rate(index, lr, warmup)
            optimizer.zero_grad()
            loss_sum = 0.0
            currents.clear()
            for batch in batches:
                loss = trl.compute_loss(model, batch) / len(batches)
                loss_sum += loss.item()
                loss.backward()
            if len(currents) != len(batches):
                raise AssertionError("TRL current logprob capture count differs")
            with np.load(
                artifacts / f"step-{index + 1:03}.npz", allow_pickle=False
            ) as native:
                summaries = {}

                check = partial(record_comparison, native, summaries)

                check(
                    "raw", ((n, p.grad.cpu().numpy().T) for n, p in parameters.items())
                )
                norm = float(
                    torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1.0)
                )
                check(
                    "clipped",
                    ((n, p.grad.cpu().numpy().T) for n, p in parameters.items()),
                )
                check(
                    "current",
                    ((str(row), value) for row, value in enumerate(currents)),
                    "logps",
                )
                optimizer.step()
                check(
                    "parameter",
                    ((n, p.detach().cpu().numpy().T) for n, p in parameters.items()),
                )
                update = ErrorSummary(STRICT_TOLERANCES["parameter"])
                update_magnitudes = {"native": 0.0, "reference": 0.0}
                for name, parameter in parameters.items():
                    native_delta = native["parameter:" + name] - initial[name]
                    reference_delta = parameter.detach().cpu().numpy().T - initial[name]
                    update.add(name, native_delta, reference_delta)
                    update_magnitudes["native"] = max(
                        update_magnitudes["native"], float(np.max(np.abs(native_delta)))
                    )
                    update_magnitudes["reference"] = max(
                        update_magnitudes["reference"],
                        float(np.max(np.abs(reference_delta))),
                    )
                summaries["update"] = update.result()
                for key in ("exp_avg", "exp_avg_sq"):
                    check(
                        key,
                        (
                            (n, optimizer.state[p][key].cpu().numpy().T)
                            for n, p in parameters.items()
                        ),
                    )
                if any(
                    float(optimizer.state[p]["step"]) != index + 1
                    for p in parameters.values()
                ):
                    raise AssertionError("TRL optimizer step mismatch")
                probes = []
                with torch.no_grad():
                    for row in (0, settings["group_size"]):
                        x, att, start, _ = torch_row(rollouts[0], row, "cuda")
                        value, _ = original_logps(model, x, att, x.shape[1] - start - 1)
                        probes.append((str(row), value.cpu().numpy()))
                check("probe", probes, "logps")
            for key, expected, observed in (
                ("loss", loss_sum, native_metrics[index]["loss"]),
                ("norm", norm, native_metrics[index]["grad_norm"]),
            ):
                stat = ErrorSummary(STRICT_TOLERANCES[key])
                stat.add(key, np.array(observed), np.array(expected))
                summaries[key] = stat.result()
            summaries.update(caches)
            gates = functional_checks(summaries)
            entry = {
                "step": index + 1,
                "rollout": rollout_index,
                "reuse": reuse,
                "lr": optimizer.param_groups[0]["lr"],
                "native": native_metrics[index],
                "parameter_change_from_initial_max_abs": update_magnitudes,
                "trl_loss": loss_sum,
                "trl_raw_grad_norm": norm,
                "comparisons": summaries,
                "strict_passed": all(
                    s["strict_passed"] for k, s in summaries.items() if k != "update"
                ),
                "functional_checks": gates,
                "functional_passed": all(gates.values()),
            }
            reports.append(entry)
            write(output / f"step-{index + 1:03}.json", entry)
            print(
                f"TRL step {index + 1}: strict={entry['strict_passed']} functional={entry['functional_passed']} "
                f"parameter_max={summaries['parameter']['max_abs_error']:.3g}",
                flush=True,
            )
    return reports, imported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--artifacts",
        required=True,
        help="Local, ignored directory for full native tensor traces",
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=25)
    parser.add_argument("--lr", type=float, default=5e-6)
    args = parser.parse_args()
    if args.steps < 2 or args.steps % 2:
        parser.error("steps must be a positive number of two-update rollout cycles")
    learning_rate(0, args.lr, args.warmup_steps)
    run, output, artifacts = Path(args.run), Path(args.output), Path(args.artifacts)
    settings = json.loads((run / "contract.json").read_text())["settings"]
    paths = [run / f"rollout-{i:05}.json" for i in range(args.steps // 2)]
    rollouts = [json.loads(p.read_text()) for p in paths]
    output.mkdir(parents=True, exist_ok=False)
    artifacts.mkdir(parents=True, exist_ok=False)
    criteria = {
        "steps": args.steps,
        "iterations_per_rollout": 2,
        "warmup_steps": args.warmup_steps,
        "lr": args.lr,
        "strict_tolerances": STRICT_TOLERANCES,
        "functional_limits": FUNCTIONAL_LIMITS,
        "initial_adapter_sha256": file_hash(run / "checkpoint-00000.npz"),
        "rollouts_sha256": {p.name: file_hash(p) for p in paths},
        "cache_protocol": "Each framework independently computes old/ref caches once per two-update rollout; Torch advantages computed independently.",
        "scope": "External canonical native archived rollouts, no sampling. This is controlled numerical replay, not a new on-policy quality run.",
        "probes": "Fixed completion logprobs on row0 and rowG of the first rollout, after each update.",
        "gate_policy": "Continue all steps on gate failures; retain original strict gates separately from predeclared functional drift gates.",
    }
    write(output / "criteria.json", criteria)
    source = {
        str(p): file_hash(p)
        for folder in ("minitorch", "trl_reference", "evaluation")
        for p in Path(folder).glob("*.py")
    }
    source["scripts/grpo_controlled_replay.py"] = file_hash(
        "scripts/grpo_controlled_replay.py"
    )
    write(output / "source-before.json", source)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    metrics = native_pass(
        run, settings, rollouts, artifacts, output, args.lr, args.warmup_steps
    )
    gc.collect()
    array_api().get_default_memory_pool().free_all_blocks()
    reports, imported = reference_pass(
        run, settings, rollouts, artifacts, output, metrics, args.lr, args.warmup_steps
    )
    report = {
        "completed_steps": len(reports),
        "strict_passed": all(r["strict_passed"] for r in reports),
        "functional_passed": all(r["functional_passed"] for r in reports),
        "strict_failed_steps": [r["step"] for r in reports if not r["strict_passed"]],
        "functional_failed_steps": [
            r["step"] for r in reports if not r["functional_passed"]
        ],
        "source_unchanged": all(file_hash(p) == sha for p, sha in source.items()),
        "initial_adapter": imported,
        "environment": environment(),
    }
    write(output / "result.json", report)
    if (
        not report["source_unchanged"]
        or not report["functional_passed"]
        or not report["strict_passed"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
