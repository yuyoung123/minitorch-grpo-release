"""Shared timing, deterministic generation and allocator-peak contracts."""

import gc
import hashlib
import json
import statistics
import time
from pathlib import Path


def source_manifest():
    """Hash model, shared helpers and entry points used by the measurement suite."""
    paths = [
        *Path("minitorch").glob("*.py"),
        *Path("evaluation").glob("*.py"),
        *Path("scripts").glob("qwen3_*.py"),
        Path("requirements.qwen3.txt"),
    ]
    return {
        p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)
    }


def load_token_batch(path, batch_size):
    """Reject malformed token files instead of silently truncating floats."""
    import numpy as np

    values = np.asarray(json.loads(Path(path).read_text(encoding="utf-8")))
    if values.ndim != 2 or values.shape[0] != batch_size or values.shape[1] < 1:
        raise ValueError("Token file must match batch size and contain nonempty rows")
    if (
        not np.issubdtype(values.dtype, np.integer)
        or np.issubdtype(values.dtype, np.bool_)
        or (values < 0).any()
    ):
        raise ValueError("Token IDs must be nonnegative integers")
    return values.astype(np.int64)


def measure(operation, sync, warmup, repeats):
    for _ in range(warmup):
        result = operation()
        sync()
        del result
    samples = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        result = operation()
        sync()
        samples.append(time.perf_counter() - start)
        del result
    return {
        "seconds": samples,
        "median_seconds": statistics.median(samples),
        "min_seconds": min(samples),
        "max_seconds": max(samples),
    }


def configure_greedy(model, pad_token_id, new_tokens):
    """Prevent HF model defaults from restoring sampling or EOS stopping."""
    from transformers import GenerationConfig

    config = GenerationConfig.from_model_config(model.config)
    config.eos_token_id = None
    config.pad_token_id = pad_token_id
    config.do_sample = False
    config.max_new_tokens = new_tokens
    config.use_cache = True
    model.generation_config = config
    return {
        "generation_config": config,
        "use_model_defaults": False,
        "do_sample": False,
        "eos_token_id": None,
    }


def memory_sample(operation, backend, sync):
    """Separate allocator peak pass; no tracker overhead in latency samples."""
    gc.collect()
    sync()
    if backend not in ("minitorch", "official"):
        raise ValueError("Unknown measurement backend")
    if backend == "minitorch":
        from minitorch.cupy_ops import array_api

        cp = array_api()
        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
        baseline = pool.used_bytes()
        peak = [baseline, pool.total_bytes()]
        previous = cp.cuda.get_allocator()

        def allocate(size):
            pointer = pool.malloc(size)
            peak[0] = max(peak[0], pool.used_bytes())
            peak[1] = max(peak[1], pool.total_bytes())
            return pointer

        cp.cuda.set_allocator(allocate)
        try:
            result = operation()
            sync()
        finally:
            cp.cuda.set_allocator(previous)
    else:
        import torch

        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = operation()
        sync()
        peak = [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]
    del result
    gc.collect()
    sync()
    return {
        "baseline_allocated_bytes": baseline,
        "peak_allocated_bytes": peak[0],
        "incremental_peak_bytes": peak[0] - baseline,
        "peak_reserved_bytes": peak[1],
    }
