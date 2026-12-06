"""Native GRPO parameter, optimizer, RNG and run-cursor persistence."""

import json
from pathlib import Path

import numpy as np

from .lora import validate_adamw_settings
from .tensor_functions import tensor_from_numpy


def save_checkpoint(trainer, path, run_state=None):
    path = Path(path)
    arrays = {}
    meta = {
        "schema": 1,
        "run_state": run_state,
        "identity": trainer.model_identity(),
        "step": trainer.step,
        "rng": trainer.rng.bit_generator.state,
        "beta": trainer.beta,
        "epsilon": trainer.epsilon,
        "max_grad_norm": trainer.max_grad_norm,
        "optimizer": {
            "lr": trainer.optimizer.lr,
            "betas": trainer.optimizer.betas,
            "eps": trainer.optimizer.eps,
            "weight_decay": trainer.optimizer.weight_decay,
        },
        "states": {},
    }
    for name, p in trainer.parameters.items():
        arrays["parameter:" + name] = p.value.to_numpy()
    for name, state in trainer.optimizer.states.items():
        meta["states"][name] = state["step"]
        for key in ("exp_avg", "exp_avg_sq"):
            arrays[key + ":" + name] = state[key].to_numpy()
    arrays["metadata"] = np.asarray(json.dumps(meta))
    # Exclusive creation keeps previous experiment evidence intact.
    with path.open("xb") as f:
        np.savez(f, **arrays)


def load_checkpoint(trainer, path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        if (
            meta["schema"] != 1
            or meta["identity"] != trainer.model_identity()
            or {k[10:] for k in data.files if k.startswith("parameter:")}
            != set(trainer.parameters)
        ):
            raise ValueError("Checkpoint parameter/schema mismatch")
        values = {n: data["parameter:" + n].copy() for n in trainer.parameters}
        states = {
            n: dict(
                step=s,
                **{k: data[k + ":" + n].copy() for k in ("exp_avg", "exp_avg_sq")},
            )
            for n, s in meta["states"].items()
        }
    for n, v in values.items():
        if v.shape != trainer.parameters[n].value.shape or not np.isfinite(v).all():
            raise ValueError("Invalid checkpoint parameter")
    for n, state in states.items():
        if n not in values or any(
            state[k].shape != values[n].shape or not np.isfinite(state[k]).all()
            for k in ("exp_avg", "exp_avg_sq")
        ):
            raise ValueError("Invalid optimizer state")
    probe_rng = np.random.default_rng()
    probe_rng.bit_generator.state = meta["rng"]
    if (
        type(meta["step"]) is not int
        or meta["step"] < 0
        or not np.isfinite([meta["beta"], meta["epsilon"], meta["max_grad_norm"]]).all()
        or meta["beta"] < 0
        or not 0 < meta["epsilon"] < 1
        or meta["max_grad_norm"] <= 0
    ):
        raise ValueError("Invalid checkpoint settings")
    validate_adamw_settings(**meta["optimizer"])
    for state in states.values():
        if (
            type(state["step"]) is not int
            or state["step"] < 1
            or (state["exp_avg_sq"] < 0).any()
        ):
            raise ValueError("Invalid optimizer step/second moment")
    t = lambda a: tensor_from_numpy(a, backend=trainer.model.backend)
    for n, v in values.items():
        trainer.parameters[n].update(t(v))
    trainer.optimizer.states = {
        n: {k: t(v) if k != "step" else v for k, v in s.items()}
        for n, s in states.items()
    }
    for k, v in meta["optimizer"].items():
        setattr(trainer.optimizer, k, v)
    trainer.step = meta["step"]
    trainer.rng.bit_generator.state = meta["rng"]
    trainer.beta, trainer.epsilon, trainer.max_grad_norm = (
        meta[k] for k in ("beta", "epsilon", "max_grad_norm")
    )
    return meta.get("run_state")
