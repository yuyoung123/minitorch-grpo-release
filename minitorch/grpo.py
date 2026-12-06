"""Native GRPO components following the repository's TRL 0.26.0 contract."""

import numpy as np

from minitorch.indexing import gather_last, index_select
from minitorch.model_state import frozen
from minitorch.nn import logsoftmax
from minitorch.tensor_functions import tensor_from_numpy


def advantages(rewards, group_size):
    r = np.asarray(rewards, dtype=np.float32)
    if (
        group_size < 2
        or r.ndim != 1
        or not r.size
        or r.size % group_size
        or not np.isfinite(r).all()
    ):
        raise ValueError("Finite rewards in complete groups of at least two required")
    groups = r.reshape(-1, group_size)
    return (
        (groups - groups.mean(1, keepdims=True))
        / (groups.std(1, ddof=1, keepdims=True) + 1e-4)
    ).reshape(-1)


def selected_logps(model, ids, mask, start=0):
    backend = model.backend
    positions = np.maximum(np.cumsum(mask, axis=1) - 1, 0)
    logits = model(
        ids,
        attention_mask=mask,
        position_ids=positions,
        logits_to_keep=ids.shape[1] - start,
    )
    logits = index_select(
        logits,
        tensor_from_numpy(np.arange(ids.shape[1] - start - 1), backend=backend),
        1,
    )
    return gather_last(
        logsoftmax(logits, 2), tensor_from_numpy(ids[:, start + 1 :], backend=backend)
    )


def validate_objective_settings(beta, epsilon):
    if not np.isfinite([beta, epsilon]).all() or beta < 0 or not 0 < epsilon < 1:
        raise ValueError("Invalid KL/clipping settings")


def objective(current, old, ref, advantage, mask, beta=0.04, epsilon=0.2):
    m = np.asarray(mask, np.float32)
    a = np.asarray(advantage, np.float32)
    if (
        m.shape != current.shape
        or a.shape != (m.shape[0],)
        or not np.isin(m, [0, 1]).all()
        or not np.isfinite(a).all()
    ):
        raise ValueError("Invalid objective shapes, advantages or mask")
    validate_objective_settings(beta, epsilon)
    if old.shape != current.shape or ref.shape != current.shape:
        raise ValueError("Log probability shapes differ")
    t = lambda x: tensor_from_numpy(np.asarray(x, np.float32), backend=current.backend)
    ratio = (current - old.detach()).exp()
    low, high = 1 - epsilon, 1 + epsilon
    clipped = (
        ratio * ((ratio > low) * (ratio < high))
        + low * ((ratio > low) * -1 + 1)
        + high * ((ratio < high) * -1 + 1)
    )
    x, y = ratio * t(a[:, None]), clipped * t(a[:, None])
    policy = x * ((x > y) * -1 + 1) + y * (x > y)
    delta = ref.detach() - current
    kl = delta.exp() - delta - 1
    weights = m / np.maximum(m.sum(1, keepdims=True), 1) / len(m)
    loss = ((-policy + beta * kl) * t(weights)).sum()
    return loss, kl


def sample_groups(
    model, prompts, group_size, max_new_tokens, rng, temperature=1.0, use_cache=True
):
    if (
        group_size < 2
        or max_new_tokens < 1
        or not np.isfinite(temperature)
        or temperature <= 0
        or not prompts
    ):
        raise ValueError("Invalid sampling settings")
    if any(
        not len(p) or len(p) + max_new_tokens > model.config.max_position_embeddings
        for p in prompts
    ):
        raise ValueError("Empty prompt or requested rollout exceeds context")
    sequences, completions, starts = [], [], []
    with frozen(model):
        for prompt in prompts:
            generated = [[] for _ in range(group_size)]
            active = np.arange(group_size)
            current = np.tile(np.asarray(prompt, np.int64), (group_size, 1))
            prefix = current
            past = None
            for _ in range(max_new_tokens):
                if use_cache:
                    output, past = model(
                        current, past_key_values=past, use_cache=True, logits_to_keep=1
                    )
                else:
                    output = model(prefix, logits_to_keep=1)
                logits = output.to_numpy()[:, -1].astype(np.float64) / temperature
                if not np.isfinite(logits).all():
                    raise FloatingPointError("Nonfinite sampling logits")
                probs = np.exp(logits - logits.max(1, keepdims=True))
                probs /= probs.sum(1, keepdims=True)
                tokens = np.asarray(
                    [rng.choice(probs.shape[1], p=row) for row in probs], np.int64
                )
                for local, original in enumerate(active):
                    generated[original].append(int(tokens[local]))
                keep = np.flatnonzero(tokens != model.config.eos_token_id)
                if not len(keep):
                    break
                if use_cache and len(keep) != len(active):
                    select = tensor_from_numpy(keep, backend=model.backend)
                    past = [
                        (index_select(k, select, 0), index_select(v, select, 0))
                        for k, v in past
                    ]
                active = active[keep]
                current = tokens[keep, None]
                if not use_cache:
                    prefix = np.concatenate([prefix[keep], current], axis=1)
            for completion in generated:
                sequences.append(list(prompt) + completion)
                completions.append(completion)
                starts.append(len(prompt))
    width = max(map(len, sequences))
    ids = np.zeros((len(sequences), width), np.int64)
    attention = np.zeros_like(ids)
    completion_mask = np.zeros((len(sequences), width - 1), np.float32)
    for row, (seq, start) in enumerate(zip(sequences, starts)):
        ids[row, : len(seq)] = seq
        attention[row, : len(seq)] = 1
        completion_mask[row, start - 1 : len(seq) - 1] = 1
    return ids, attention, completion_mask, completions


def gsm8k_reward(tokenizer, answers, group_size):
    """Bind prompt-ordered gold answers to prompt-major sampled token groups."""
    from evaluation.gsm8k_protocol import accuracy_reward

    gold = [answer for answer in answers for _ in range(group_size)]

    def score(completions):
        texts = tokenizer.batch_decode(completions, skip_special_tokens=True)
        return accuracy_reward(texts, gold)

    return score
