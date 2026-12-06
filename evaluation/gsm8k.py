"""One prompt/scoring contract shared by MiniTorch and official evaluation."""

from evaluation.gsm8k_protocol import SYSTEM_PROMPT, parse_answer


def evaluation_protocol(batch_size, threads, backend, max_completion_length=512):
    if not isinstance(backend, str) or not backend.strip():
        raise ValueError("backend must be a nonempty name")
    for name, value in [
        ("batch_size", batch_size),
        ("threads", threads),
        ("max_completion_length", max_completion_length),
    ]:
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    return {
        "system_prompt": SYSTEM_PROMPT,
        "enable_thinking": False,
        "answer_parser": "strict-final-hash-number-v1",
        "decoding": "greedy",
        "max_completion_length": max_completion_length,
        "precision": "fp32",
        "backend": backend,
        "use_cache": True,
        "batch_size": batch_size,
        "threads": threads,
    }


def validate_protocol(protocol):
    """Match supported semantics, deriving batch/thread settings from the run."""
    keys = {
        "system_prompt",
        "enable_thinking",
        "answer_parser",
        "decoding",
        "max_completion_length",
        "precision",
        "backend",
        "use_cache",
        "batch_size",
        "threads",
    }
    if not isinstance(protocol, dict) or set(protocol) != keys:
        raise ValueError("Incomplete or unsupported evaluation protocol fields")
    expected = evaluation_protocol(
        protocol["batch_size"],
        protocol["threads"],
        protocol["backend"],
        protocol["max_completion_length"],
    )
    if protocol != expected:
        raise ValueError("Unsupported or changed evaluation protocol")


def prediction_record(example, tokens, tokenizer):
    tokens = [int(token) for token in tokens]
    if tokenizer.eos_token_id in tokens:
        tokens = tokens[: tokens.index(tokenizer.eos_token_id) + 1]
    if not tokens:
        raise ValueError("A completion must contain at least one token")
    completion = tokenizer.decode(tokens, skip_special_tokens=True)
    prediction = parse_answer(completion)
    gold = parse_answer(example["answer"])
    if gold is None:
        raise ValueError(f"Malformed gold answer for example {example['id']}")
    return {
        "id": example["id"],
        "question": example["question"],
        "completion": completion,
        "prediction": None if prediction is None else str(prediction),
        "gold": str(gold),
        "correct": prediction is not None and prediction == gold,
        "valid": prediction is not None,
        "tokens": len(tokens),
        "truncated": tokens[-1] != tokenizer.eos_token_id,
        "completion_ids": tokens,
    }


def compare_protocols(left, right):
    """Require matched inference semantics while allowing backend names to differ."""
    normalized = []
    for protocol in (left, right):
        core = dict(protocol)
        if core.pop("attention_implementation", "eager") != "eager":
            raise ValueError("This comparison requires eager attention semantics")
        validate_protocol(core)
        core.pop("backend")
        normalized.append(core)
    if normalized[0] != normalized[1]:
        raise ValueError("Evaluation protocols differ")


def prediction_metrics(rows):
    n = len(rows)
    correct = sum(row["correct"] for row in rows)
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else None,
        "mean_reward": correct / n if n else None,
        "validity": sum(row["valid"] for row in rows) / n if n else None,
        "truncation_rate": sum(row["truncated"] for row in rows) / n if n else None,
        "mean_completion_tokens": sum(row["tokens"] for row in rows) / n if n else None,
    }


def compare_predictions(minitorch, official):
    from decimal import Decimal

    if not minitorch or len(minitorch) != len(official):
        raise ValueError("Comparison requires equal, nonempty prediction sets")
    ids = [r["id"] for r in minitorch]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate example IDs")
    result = {
        "n": len(ids),
        "minitorch_correct": 0,
        "official_correct": 0,
        "both_correct": 0,
        "both_wrong": 0,
        "minitorch_only_correct": 0,
        "official_only_correct": 0,
        "exact_completion_matches": 0,
        "numeric_prediction_matches": 0,
        "differences": [],
    }
    for mini_row, official_row in zip(minitorch, official):
        if (mini_row["id"], mini_row["gold"]) != (
            official_row["id"],
            official_row["gold"],
        ):
            raise ValueError("Example ID/gold answer mismatch")
        mini_correct, official_correct = (
            bool(mini_row["correct"]),
            bool(official_row["correct"]),
        )
        result["minitorch_correct"] += mini_correct
        result["official_correct"] += official_correct
        if mini_correct and official_correct:
            key = "both_correct"
        elif not mini_correct and not official_correct:
            key = "both_wrong"
        elif mini_correct:
            key = "minitorch_only_correct"
        else:
            key = "official_only_correct"
        result[key] += 1
        same_tokens = mini_row["completion_ids"] == official_row["completion_ids"]
        result["exact_completion_matches"] += same_tokens
        mini_prediction = (
            None if mini_row["prediction"] is None else Decimal(mini_row["prediction"])
        )
        official_prediction = (
            None
            if official_row["prediction"] is None
            else Decimal(official_row["prediction"])
        )
        result["numeric_prediction_matches"] += mini_prediction == official_prediction
        if not same_tokens:
            mini_tokens, official_tokens = (
                mini_row["completion_ids"],
                official_row["completion_ids"],
            )
            index = next(
                (
                    i
                    for i, (x, y) in enumerate(zip(mini_tokens, official_tokens))
                    if x != y
                ),
                min(len(mini_tokens), len(official_tokens)),
            )
            result["differences"].append(
                {
                    "id": mini_row["id"],
                    "first_divergence_index": index,
                    "minitorch_token": mini_tokens[index]
                    if index < len(mini_tokens)
                    else None,
                    "official_token": official_tokens[index]
                    if index < len(official_tokens)
                    else None,
                    "minitorch_prediction": mini_row["prediction"],
                    "official_prediction": official_row["prediction"],
                    "minitorch_correct": mini_correct,
                    "official_correct": official_correct,
                    "minitorch_tokens": len(mini_tokens),
                    "official_tokens": len(official_tokens),
                }
            )
    result["minitorch_accuracy"] = result["minitorch_correct"] / len(ids)
    result["official_accuracy"] = result["official_correct"] / len(ids)
    result["official_minus_minitorch_accuracy"] = (
        result["official_accuracy"] - result["minitorch_accuracy"]
    )
    result["correctness_agreement"] = (
        result["both_correct"] + result["both_wrong"]
    ) / len(ids)
    return result
