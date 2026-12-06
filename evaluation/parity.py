"""Pure array checks for fixed-input model parity; no model execution."""

import numpy as np


def next_token_targets(input_ids, attention_mask):
    ids, mask = np.asarray(input_ids), np.asarray(attention_mask)
    if ids.ndim != 2 or ids.shape != mask.shape or ids.shape[1] < 2:
        raise ValueError(
            "Next-token comparison requires matching (batch, sequence >= 2) arrays"
        )
    valid = mask[:, :-1].astype(bool) & mask[:, 1:].astype(bool)
    if not valid.any():
        raise ValueError("No valid next-token pairs")
    return ids[:, 1:], valid


def compare_arrays(actual, reference, valid_mask, atol, rtol):
    actual, reference = np.asarray(actual), np.asarray(reference)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if (
        actual.shape != reference.shape
        or actual.shape[: valid_mask.ndim] != valid_mask.shape
    ):
        raise ValueError("Parity array shapes differ")
    if not valid_mask.any():
        raise ValueError("No valid values to compare")
    actual, reference = actual[valid_mask], reference[valid_mask]
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("Nonfinite values in model parity comparison")
    delta = np.abs(actual - reference)
    return {
        "max_absolute_error": float(delta.max()),
        "mean_absolute_error": float(delta.mean()),
        "max_relative_error_with_1e-5_floor": float(
            (delta / np.maximum(np.abs(reference), 1e-5)).max()
        ),
        "atol": atol,
        "rtol": rtol,
        "passed": bool(np.allclose(actual, reference, atol=atol, rtol=rtol)),
    }
