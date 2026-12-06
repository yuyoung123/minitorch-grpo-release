"""Streaming, float64 error summaries for fixed-data trajectory diagnostics."""

import math

import numpy as np

STRICT_TOLERANCES = {
    "raw": {"atol": 3e-5, "rtol": 2e-3},
    "clipped": {"atol": 3e-6, "rtol": 2e-3},
    "parameter": {"atol": 3e-6, "rtol": 3e-4},
    "exp_avg": {"atol": 3e-7, "rtol": 2e-3},
    "exp_avg_sq": {"atol": 3e-9, "rtol": 2e-3},
    "logps": {"atol": 3e-4, "rtol": 1e-4},
    "loss": {"atol": 1e-6, "rtol": 1e-4},
    "norm": {"atol": 2e-4, "rtol": 2e-3},
    "advantage": {"atol": 1e-6, "rtol": 1e-5},
}

FUNCTIONAL_LIMITS = {
    "gradient_relative_l2": 1e-3,
    "gradient_cosine_min": 0.99999,
    "moment_relative_l2": 1e-3,
    "adapter_update_relative_l2": 0.01,
}


def learning_rate(step, lr, warmup_steps):
    """The native schedule uses the zero-based optimizer update index."""
    if step < 0 or not math.isfinite(lr) or lr <= 0 or warmup_steps < 0:
        raise ValueError("Invalid replay schedule")
    return lr if warmup_steps == 0 else lr * min(1.0, step / warmup_steps)


class ErrorSummary:
    """Check every coordinate while retaining bounded compact diagnostics."""

    def __init__(self, tolerance):
        self.tolerance = tolerance
        self.count = self.tensors = self.failed_elements = self.failed_tensors = 0
        self.error_sq = self.actual_sq = self.expected_sq = self.dot = 0.0
        self.worst = []

    def add(self, name, actual, expected):
        actual, expected = np.asarray(actual), np.asarray(expected)
        if actual.shape != expected.shape or not actual.size:
            raise ValueError(f"Mismatched/empty replay tensor: {name}")
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise FloatingPointError(f"Nonfinite replay tensor: {name}")
        a, e = actual.astype(np.float64), expected.astype(np.float64)
        delta = a - e
        error = np.abs(delta)
        coordinate = np.unravel_index(int(error.argmax()), error.shape)
        failed = int(np.count_nonzero(~np.isclose(actual, expected, **self.tolerance)))
        self.count += actual.size
        self.tensors += 1
        self.failed_elements += failed
        self.failed_tensors += int(failed > 0)
        self.error_sq += float(np.sum(delta * delta))
        self.actual_sq += float(np.sum(a * a))
        self.expected_sq += float(np.sum(e * e))
        self.dot += float(np.sum(a * e))
        self.worst.append(
            {
                "tensor": name,
                "max_abs_error": float(error[coordinate]),
                "coordinate": [int(i) for i in coordinate],
                "native": float(actual[coordinate]),
                "trl": float(expected[coordinate]),
                "failed_elements": failed,
            }
        )
        self.worst = sorted(self.worst, key=lambda r: r["max_abs_error"], reverse=True)[
            :5
        ]

    def result(self):
        if not self.count:
            raise ValueError("No replay tensors compared")
        norm_product = math.sqrt(self.actual_sq * self.expected_sq)
        cosine = (
            self.dot / norm_product
            if norm_product
            else float(self.actual_sq == self.expected_sq == 0)
        )
        return {
            "elements": int(self.count),
            "tensors": self.tensors,
            "failed_elements": self.failed_elements,
            "failed_tensors": self.failed_tensors,
            "strict_passed": self.failed_elements == 0,
            "max_abs_error": self.worst[0]["max_abs_error"],
            "rms_error": math.sqrt(self.error_sq / self.count),
            "relative_l2": math.sqrt(self.error_sq)
            / max(math.sqrt(self.expected_sq), 1e-30),
            "cosine": float(np.clip(cosine, -1.0, 1.0)),
            "worst": self.worst,
        }


def functional_checks(comparisons):
    """A separate declared gate; never replaces the original coordinate gate."""
    checks = {
        key: comparisons[key]["strict_passed"]
        for key in ("loss", "norm", "current", "probe", "old", "ref", "advantage")
    }
    for key in ("raw", "clipped"):
        checks[key + "_relative_l2"] = (
            comparisons[key]["relative_l2"] <= FUNCTIONAL_LIMITS["gradient_relative_l2"]
        )
        checks[key + "_cosine"] = (
            comparisons[key]["cosine"] >= FUNCTIONAL_LIMITS["gradient_cosine_min"]
        )
    for key in ("exp_avg", "exp_avg_sq"):
        checks[key + "_relative_l2"] = (
            comparisons[key]["relative_l2"] <= FUNCTIONAL_LIMITS["moment_relative_l2"]
        )
    checks["adapter_update_relative_l2"] = (
        comparisons["update"]["relative_l2"]
        <= FUNCTIONAL_LIMITS["adapter_update_relative_l2"]
    )
    return checks
