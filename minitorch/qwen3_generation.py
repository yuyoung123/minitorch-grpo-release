"""Optional greedy decoding helpers; model computation stays in Qwen3.forward.

Cached batch decoding is inference-only. The uncached path remains available.
"""

import numpy as np

from .indexing import index_select, integer_indices
from .tensor_functions import tensor_from_numpy


def _greedy_tokens(logits):
    from .cupy_ops import array_api, device_array

    cp = array_api()
    values = device_array(logits)[:, -1]
    if not bool(cp.isfinite(values).all()):
        raise FloatingPointError("Nonfinite model logits during generation")
    return cp.asnumpy(cp.argmax(values, axis=-1))


def generate_batch(
    model,
    input_ids,
    attention_mask=None,
    max_new_tokens=512,
    eos_token_id=None,
    progress=None,
):
    """Frozen-model, left-padded greedy decoding with per-layer KV cache.

    Return generated token lists, including the first EOS, for each prompt.
    Finished rows leave the compute batch; outputs preserve prompt order.
    """
    ids = integer_indices(input_ids, model.config.vocab_size)
    if ids.ndim != 2 or not ids.size:
        raise ValueError("Expected a nonempty padded batch")
    valid = np.ones_like(ids) if attention_mask is None else np.asarray(attention_mask)
    if (
        valid.shape != ids.shape
        or not np.isin(valid, [0, 1]).all()
        or not np.all(valid[:, -1] == 1)
    ):
        raise ValueError("Expected left-padded prompts with a valid final token")
    if np.any(np.diff(valid, axis=1) < 0):
        raise ValueError("generate_batch requires left padding")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    eos = model.config.eos_token_id if eos_token_id is None else eos_token_id
    finished = np.zeros(ids.shape[0], dtype=bool)
    generated = [[] for _ in range(ids.shape[0])]
    active_rows = np.arange(ids.shape[0])
    past = None
    current = ids
    for step in range(max_new_tokens):
        positions = np.maximum(np.cumsum(valid, axis=1) - 1, 0)
        positions = np.where(valid == 0, 1, positions)[:, -current.shape[1] :]
        logits, past = model(
            current,
            valid,
            positions,
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
        tokens = _greedy_tokens(logits)
        for local, original in enumerate(active_rows):
            generated[original].append(int(tokens[local]))
            finished[original] = tokens[local] == eos
        if progress is not None:
            progress(step + 1, generated, finished)
        if finished.all():
            break
        keep = np.flatnonzero(tokens != eos)
        if len(keep) != len(active_rows):
            select = tensor_from_numpy(keep, backend=model.backend)
            past = [
                (index_select(key, select, 0), index_select(value, select, 0))
                for key, value in past
            ]
            valid = valid[keep]
            active_rows = active_rows[keep]
        current = tokens[keep, None]
        valid = np.concatenate(
            [valid, np.ones((len(keep), 1), dtype=valid.dtype)], axis=1
        )
    return generated


def generate(
    model, input_ids, max_new_tokens=16, eos_token_id=None, attention_mask=None
):
    """Single-prompt greedy decoding, recomputing the prefix (no KV cache)."""
    ids = integer_indices(input_ids, model.config.vocab_size)
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise ValueError("generate currently supports one nonempty prompt")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    valid = np.ones_like(ids) if attention_mask is None else np.asarray(attention_mask)
    if (
        valid.shape != ids.shape
        or not np.isin(valid, [0, 1]).all()
        or valid[0, -1] != 1
    ):
        raise ValueError("Generation requires a binary mask with a valid final token")
    eos = model.config.eos_token_id if eos_token_id is None else eos_token_id
    for _ in range(max_new_tokens):
        positions = np.maximum(np.cumsum(valid, axis=1) - 1, 0)
        positions = np.where(valid == 0, 1, positions)
        logits = model(ids, attention_mask=valid, position_ids=positions)
        token = int(_greedy_tokens(logits)[0])
        ids = np.concatenate([ids, [[token]]], axis=1)
        valid = np.concatenate([valid, [[1]]], axis=1)
        if token == eos:
            break
    return ids
