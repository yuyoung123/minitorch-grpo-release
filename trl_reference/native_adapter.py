"""Import MiniTorch adapter initialization without importing its GPU runtime."""

import json

import numpy as np
import torch

from evaluation.artifacts import file_hash


def restore_initial_adapter(model, checkpoint):
    """Validate the complete adapter before copying any tensor into PEFT."""
    parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    values = {}
    with np.load(checkpoint, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        if metadata["step"] != 0:
            raise ValueError("Expected an untrained step-zero native checkpoint")
        identity = metadata.get("identity", {})
        for key, expected in identity.get("config", {}).items():
            if getattr(model.config, key, None) != expected:
                raise ValueError(f"Native and PEFT base configurations differ: {key}")
        modules = dict(model.named_modules())
        for name, expected in identity.get("adapter_scales", {}).items():
            module = modules.get("base_model.model" + name)
            if module is None or module.scaling.get("default") != expected:
                raise ValueError(f"Native and PEFT adapter scales differ: {name}")
        names = {
            "base_model.model." + k[10:] + ".default.weight": k
            for k in archive.files
            if k.startswith("parameter:")
        }
        if names.keys() != parameters.keys():
            raise ValueError("Native and PEFT trainable parameter names differ")
        for name, parameter in parameters.items():
            value = archive[names[name]].T.copy()
            if (
                value.shape != tuple(parameter.shape)
                or not np.isfinite(value).all()
                or value.dtype != np.float32
                or parameter.dtype != torch.float32
            ):
                raise ValueError(f"Invalid initial adapter tensor: {name}")
            values[name] = value
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(torch.from_numpy(values[name]).to(parameter.device))
            np.testing.assert_array_equal(
                parameter.detach().cpu().numpy(), values[name]
            )
    return {
        "path": str(checkpoint),
        "sha256": file_hash(checkpoint),
        "step": 0,
        "tensors": len(values),
        "exact_roundtrip_verified": True,
    }
