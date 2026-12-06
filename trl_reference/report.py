"""Plot learning diagnostics and aggregate warmup-excluded phase timings."""

import json
import statistics
from collections import defaultdict
from pathlib import Path

from evaluation.artifacts import read_jsonl, write_json


def report(directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(directory)
    logs = read_jsonl(root / "metrics.jsonl")
    keys = [
        "reward",
        "reward_std",
        "loss",
        "kl",
        "entropy",
        "completions/mean_length",
        "grad_norm",
        "clip_ratio/region_mean",
        "frac_reward_zero_std",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for ax, key in zip(axes.flat, keys):
        points = [(row["step"], row[key]) for row in logs if key in row]
        if points:
            ax.plot(*zip(*points), marker=".")
        ax.set(title=key, xlabel="Optimizer step")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(root / "learning_curves.png", dpi=160)
    plt.close(fig)
    seconds, counts, tokens = defaultdict(float), defaultdict(int), defaultdict(int)
    profile = read_jsonl(root / "profile.jsonl")
    iteration_times = []
    for row in profile:
        if row["warmup"]:
            continue
        stage = row["stage"]
        if "seconds" in row:
            seconds[stage] += row["seconds"]
            counts[stage] += 1
            if stage == "iteration":
                iteration_times.append(row["seconds"])
        tokens[stage] += row.get("tokens", 0)
    config = (
        json.loads((root / "config.json").read_text())
        if (root / "config.json").exists()
        else {}
    )
    numerics = (
        read_jsonl(root / "numerics.jsonl")
        if (root / "numerics.jsonl").exists()
        else None
    )
    summary = {
        "seconds": dict(seconds),
        "calls": dict(counts),
        "tokens": dict(tokens),
        "rollout_tokens_per_second": tokens["rollout_tokens"] / seconds["rollout"]
        if seconds["rollout"]
        else None,
        "update_tokens_per_iteration_second": tokens["update_tokens"]
        / seconds["iteration"]
        if seconds["iteration"]
        else None,
        "mean_iteration_seconds": statistics.mean(iteration_times)
        if iteration_times
        else None,
        "median_iteration_seconds": statistics.median(iteration_times)
        if iteration_times
        else None,
        "peak_memory_bytes_all_steps": {
            key: max((r[key] for r in profile if key in r), default=None)
            for key in ("peak_allocated_bytes", "peak_reserved_bytes")
        },
        "optimizer_attempts_recorded": len(numerics) if numerics is not None else None,
        "optimizer_updates_skipped": sum(r["optimizer_step_skipped"] for r in numerics)
        if numerics is not None
        else None,
        "failure_capture_enabled": config.get("capture_failure", False),
        "note": "Warmup excluded. policy_forward is inside forward_and_loss; do not sum nested stages. "
        "Update token count includes repeated optimization passes. Synchronized profiling adds overhead. "
        "Memory includes warmup; failure capture adds diagnostic overhead and is not suitable for benchmarking.",
    }
    write_json(root / "profile_summary.json", summary)
    stages = [
        key
        for key in (
            "rollout",
            "old_or_reference_logprobs",
            "reward",
            "forward_and_loss",
            "backward",
            "optimizer",
        )
        if counts[key]
    ]
    if stages:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.barh(stages, [seconds[key] for key in stages])
        ax.set(
            xlabel="Total seconds after warmup",
            title="Measured stages (nested policy_forward excluded)",
        )
        fig.tight_layout()
        fig.savefig(root / "stage_times.png", dpi=160)
        plt.close(fig)
