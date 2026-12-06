"""Strict, streaming official safetensors -> FP32 MiniTorch parameter loading."""

import json
from pathlib import Path

import numpy as np


def checkpoint_tensors(directory):
    # PyTorch is used only to decode safetensors BF16 into FP32 on disk load.
    # It is never used to execute the MiniTorch model.
    from safetensors import safe_open

    root = Path(directory).resolve()
    index = root / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        filenames = sorted(set(mapping.values()))
    else:
        mapping = None
        filenames = ["model.safetensors"]
    seen = set()
    for filename in filenames:
        # Check the shard name before following file symlinks: normal HF Hub
        # snapshots link weights to a sibling blobs directory.
        if (
            filename in ("", ".", "..")
            or Path(filename).name != filename
            or Path(filename).is_absolute()
        ):
            raise ValueError("Invalid checkpoint shard path")
        path = root / filename
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in seen or (
                    mapping is not None and mapping.get(key) != filename
                ):
                    raise ValueError(f"Duplicate or incorrectly indexed tensor: {key}")
                seen.add(key)
                yield key, handle.get_tensor(key).float().numpy()
    if mapping is not None and seen != set(mapping):
        raise ValueError("Checkpoint index and shard tensors differ")


def load_state_dict(model, tensors):
    """Consume (name, NumPy tensor) pairs without a second full-model copy."""
    parameters = dict(model.named_parameters())
    seen, loaded = set(), set()
    tied_head = None
    for name, value in tensors:
        if name in seen:
            raise ValueError(f"Duplicate weight: {name}")
        seen.add(name)
        value = np.asarray(value, dtype=np.float32)
        if name == "lm_head.weight" and model.config.tie_word_embeddings:
            tied_head = value.copy()
            continue
        if name not in parameters:
            raise ValueError(f"Unexpected checkpoint weight: {name}")
        target = parameters[name].value
        # Only Linear matrices transpose. Embedding and RMSNorm do not.
        if value.ndim == 2 and name != "model.embed_tokens.weight":
            value = value.T
        if value.shape != target.shape:
            raise ValueError(
                f"Weight shape mismatch for {name}: {value.shape} != {target.shape}"
            )
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint weight: {name}")
        target._tensor._storage.set(np.ascontiguousarray(value).reshape(-1))
        loaded.add(name)
    if loaded != set(parameters):
        raise ValueError(
            f"Missing checkpoint weights: {sorted(set(parameters) - loaded)}"
        )
    if tied_head is not None and not np.array_equal(
        tied_head, model.model.embed_tokens.weight.value.to_numpy()
    ):
        raise ValueError("Tied lm_head differs from embedding")
    return {
        "loaded_tensors": len(loaded),
        "parameter_count": sum(p.value.size for p in parameters.values()),
        "storage_dtype": "float32",
        "tied_word_embeddings": model.config.tie_word_embeddings,
        "all_weights_loaded": True,
    }


def load_weights(model, directory):
    return load_state_dict(model, checkpoint_tensors(directory))
