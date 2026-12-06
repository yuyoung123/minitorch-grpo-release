"""Run inside a single-GPU allocation before downloading/starting training."""

import json

import torch

if not torch.cuda.is_available():
    raise SystemExit(
        "CUDA unavailable: request a GPU compute node, not the login node."
    )
if torch.cuda.device_count() != 1:
    raise SystemExit("Request one visible GPU; this pipeline is single-device.")
props = torch.cuda.get_device_properties(0)
capability = torch.cuda.get_device_capability(0)
native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
info = {
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "device": props.name,
    "memory_gib": props.total_memory / 1024**3,
    "compute_capability": capability,
    "built_architectures": torch.cuda.get_arch_list(),
    "native_bf16": native_bf16,
    "training_precision": "bf16" if native_bf16 else "fp16",
}
print(json.dumps(info, indent=2), flush=True)
# Exercise actual kernels, autocast, and gradient scaling, not just discovery.
layer = torch.nn.Linear(64, 64, device="cuda")
optimizer = torch.optim.AdamW(layer.parameters(), lr=1e-4)
scaler = torch.amp.GradScaler("cuda", enabled=not native_bf16)
with torch.autocast("cuda", dtype=torch.bfloat16 if native_bf16 else torch.float16):
    loss = layer(torch.randn(8, 64, device="cuda")).float().square().mean()
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
assert all(torch.isfinite(p.grad).all().item() for p in layer.parameters())
scaler.step(optimizer)
scaler.update()
torch.cuda.synchronize()
print("CUDA forward/backward/optimizer check passed.")
