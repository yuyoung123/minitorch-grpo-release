"""Shared GSM8K prompts, rewards and deterministic train/validation splits."""

import random
import re
from decimal import Decimal, InvalidOperation

SYSTEM_PROMPT = (
    "Solve the math problem. Give a short calculation, then end with a line containing "
    "#### followed by the numeric answer. For example, if the answer is 42, the final "
    "line is: #### 42\nDo not put brackets, units, or any other text on the final line."
)
# Require a final answer line. Never reward an incidental number in reasoning.
NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+")


def parse_answer(text):
    if not isinstance(text, str):
        return None
    tail = text.strip().splitlines()
    if not tail or not tail[-1].strip().startswith("####"):
        return None
    value = tail[-1].strip()[4:].strip()
    if not NUMBER.fullmatch(value):
        return None
    try:
        return Decimal(value.replace(",", ""))
    except InvalidOperation:
        return None


def completion_text(completion):
    if isinstance(completion, str):
        return completion
    return "\n".join(m.get("content", "") or "" for m in completion)


def accuracy_reward(completions, answer, **kwargs):
    if len(completions) != len(answer):
        raise ValueError("Completion and answer counts differ")
    rewards = []
    for completion, target in zip(completions, answer):
        gold = parse_answer(target)
        if gold is None:
            raise ValueError("Malformed GSM8K gold answer")
        prediction = parse_answer(completion_text(completion))
        rewards.append(float(prediction is not None and prediction == gold))
    return rewards


def split_ids(size, validation_size, seed):
    if not 0 < validation_size < size:
        raise ValueError("Validation size must be between zero and dataset size")
    ids = list(range(size))
    random.Random(seed).shuffle(ids)
    return ids[validation_size:], ids[:validation_size]
