"""Download and validate the official Qwen3-0.6B checkpoint in MiniTorch.

Run from the repository root: python -m scripts.qwen3_validate download
or python -m scripts.qwen3_validate verify --output runs/qwen3-parity
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

from evaluation.artifacts import CHECKPOINT_RECORD, file_hash, write_json

os.environ.setdefault("HF_HOME", str(Path.cwd() / ".cache/huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL = "Qwen/Qwen3-0.6B"
PIN = CHECKPOINT_RECORD


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_json(path, data)


def download(revision=None):
    from huggingface_hub import HfApi, snapshot_download

    sha = HfApi().model_info(MODEL, revision=revision or "main").sha
    print(f"Downloading {MODEL}@{sha}", flush=True)
    snapshot = snapshot_download(
        MODEL,
        revision=sha,
        local_dir=str(Path(".cache") / "checkpoints" / f"qwen3-0.6b-{sha}"),
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.jinja",
            "LICENSE",
            "README.md",
        ],
    )
    hashes = {p.name: file_hash(p) for p in Path(snapshot).iterdir() if p.is_file()}
    record = {"model": MODEL, "revision": sha, "snapshot": snapshot, "sha256": hashes}
    write(PIN, record)
    print(f"Complete checkpoint pinned in {PIN}", flush=True)
    return record


def verify(output, threads=4, generation_tokens=16, reference_device="cuda"):
    import numba
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if reference_device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU-to-GPU verification requires CUDA PyTorch")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from evaluation.parity import compare_arrays, next_token_targets
    from minitorch import TensorBackend
    from minitorch.cupy_ops import CupyOps, array_api, device_info
    from minitorch.qwen3 import Qwen3ForCausalLM

    if not PIN.exists():
        raise ValueError("Download the checkpoint first")
    record = json.loads(PIN.read_text(encoding="utf-8"))
    if record["model"] != MODEL:
        raise ValueError("This validation must use Qwen3-0.6B")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new validation output directory")
    output.mkdir(parents=True, exist_ok=True)
    snapshot = record["snapshot"]
    for name, expected in record["sha256"].items():
        if file_hash(Path(snapshot) / name) != expected:
            raise ValueError(f"Checkpoint file changed: {name}")
    numba.set_num_threads(threads)
    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, padding_side="left"
    )
    prompts = ["The capital of France is", "2 + 3 =", "Hello!"]
    inputs = tokenizer(
        prompts, return_tensors="pt", padding=True, add_special_tokens=False
    )
    ids = inputs["input_ids"].numpy()
    mask = inputs["attention_mask"].numpy()
    positions = np.maximum(mask.cumsum(1) - 1, 0)
    # Only valid query tokens are evaluated for padded batches. Fully masked
    # query rows are an attention-backend convention, not a model prediction.
    print(
        f"Running Hugging Face FP32/eager reference on {reference_device}", flush=True
    )
    hf = (
        AutoModelForCausalLM.from_pretrained(
            snapshot,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        .to(reference_device)
        .eval()
    )
    hf.generation_config = GenerationConfig.from_model_config(hf.config)
    if hf.config.hidden_size != 1024 or hf.config.num_hidden_layers != 28:
        raise ValueError("Expected the official Qwen3-0.6B architecture")
    generation_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 2 + 3? Answer with just the number."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    gen_ids = tokenizer(
        generation_prompt, return_tensors="pt", add_special_tokens=False
    )["input_ids"]
    with torch.no_grad():
        result = hf(
            **{key: value.to(reference_device) for key, value in inputs.items()},
            position_ids=torch.tensor(positions, device=reference_device),
            output_hidden_states=True,
            use_cache=False,
        )
        expected_logits = result.logits.cpu().numpy().copy()
        expected_states = [s.cpu().numpy().copy() for s in result.hidden_states]
        generation = (
            hf.generate(
                gen_ids.to(reference_device),
                max_new_tokens=generation_tokens,
                do_sample=False,
                use_cache=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            .cpu()
            .numpy()
        )
        cached_reference = (
            hf.generate(
                **{key: value.to(reference_device) for key, value in inputs.items()},
                max_new_tokens=generation_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            .cpu()
            .numpy()[:, ids.shape[1] :]
        )
    del result, hf
    gc.collect()
    torch.cuda.empty_cache()
    print("Loading all official weights into MiniTorch FP32", flush=True)
    start = time.perf_counter()
    mt = Qwen3ForCausalLM.from_pretrained(snapshot, backend=TensorBackend(CupyOps))
    array_api().cuda.get_current_stream().synchronize()
    load_seconds = time.perf_counter() - start
    print(f"Loaded {mt.weight_report}; running 28 layers", flush=True)
    start = time.perf_counter()
    actual, states = mt(ids, mask, positions, output_hidden_states=True)
    array_api().cuda.get_current_stream().synchronize()
    forward_seconds = time.perf_counter() - start

    def compare(a, b, atol, rtol):
        return compare_arrays(a, b, mask, atol, rtol)

    if (
        len(states) != len(expected_states)
        or len(states) != mt.config.num_hidden_layers + 1
    ):
        raise AssertionError(
            "Hidden-state count differs from the configured layer count"
        )
    layers = [
        compare(a.to_numpy(), b, 2e-4, 2e-4) for a, b in zip(states, expected_states)
    ]
    logits = compare(actual.to_numpy(), expected_logits, 5e-4, 5e-4)
    # Compare selected next-token log probabilities from full-vocabulary
    # log-softmax, using the same fixed token targets.
    from minitorch.indexing import gather_last, index_select
    from minitorch.nn import logsoftmax
    from minitorch.tensor_functions import tensor_from_numpy

    targets, pair_mask = next_token_targets(ids, mask)
    query_logits = index_select(
        actual, tensor_from_numpy(np.arange(ids.shape[1] - 1), backend=mt.backend), 1
    )
    selected = gather_last(
        logsoftmax(query_logits, 2), tensor_from_numpy(targets, backend=mt.backend)
    ).to_numpy()
    expected_logps = (
        torch.log_softmax(torch.from_numpy(expected_logits[:, :-1]).to("cuda"), -1)
        .gather(-1, torch.tensor(targets, device="cuda")[..., None])
        .squeeze(-1)
        .cpu()
        .numpy()
    )
    logps = compare_arrays(selected, expected_logps, pair_mask, 5e-4, 5e-4)
    print(f"Checking greedy generation (up to {generation_tokens} tokens)", flush=True)
    generated = mt.generate(
        gen_ids.numpy(),
        max_new_tokens=generation_tokens,
        eos_token_id=tokenizer.eos_token_id,
    )
    cached = mt.generate_batch(
        ids, mask, max_new_tokens=generation_tokens, eos_token_id=tokenizer.eos_token_id
    )
    expected_cached = []
    for row in cached_reference.tolist():
        if tokenizer.eos_token_id in row:
            row = row[: row.index(tokenizer.eos_token_id) + 1]
        expected_cached.append(row)
    cached_check = {
        "passed": cached == expected_cached,
        "minitorch_ids": cached,
        "hf_ids": expected_cached,
    }
    result = {
        "model": MODEL,
        "revision": record["revision"],
        "checkpoint_sha256": record["sha256"],
        "parity_protocol_version": 2,
        "log_prob_targets": "Adjacent next-token pairs; both positions valid; final query excluded",
        "model_config": json.loads(
            (Path(snapshot) / "config.json").read_text(encoding="utf-8")
        ),
        "source_sha256": {
            p.resolve().relative_to(Path.cwd().resolve()).as_posix(): file_hash(p)
            for p in [
                *sorted(Path("minitorch").glob("*.py")),
                *sorted(Path("evaluation").glob("*.py")),
                Path(__file__),
            ]
        },
        "precision": "float32",
        "attention": "eager",
        "backend": "MiniTorch CupyOps (CUDA)",
        "reference_device": reference_device,
        "reference_backend": "Hugging Face Transformers FP32/eager",
        "reduction_accumulator": "float64 local accumulator; tensor storage remains float32",
        "threads": threads,
        "versions": {
            name: __import__(name).__version__
            for name in ["torch", "transformers", "numba", "numpy", "safetensors"]
        },
        "weights": mt.weight_report,
        "input_ids": ids.tolist(),
        "attention_mask": mask.tolist(),
        "position_ids": positions.tolist(),
        "hidden_states": layers,
        "logits": logits,
        "selected_log_probs": logps,
        "greedy_generation": {
            "passed": bool(np.array_equal(generated, generation)),
            "max_new_tokens": generation_tokens,
            "prompt_ids": gen_ids.tolist(),
            "hf_ids": generation.tolist(),
            "minitorch_ids": generated.tolist(),
            "completion": tokenizer.decode(
                generated[0, gen_ids.shape[1] :], skip_special_tokens=True
            ),
        },
        "load_seconds": load_seconds,
        "forward_seconds_including_first_jit": forward_seconds,
        "note": "Full official 0.6B weights; valid-token FP32 parity, not a GPU benchmark or GRPO result.",
    }
    result["passed"] = (
        all(x["passed"] for x in layers)
        and logits["passed"]
        and logps["passed"]
        and result["greedy_generation"]["passed"]
    )
    result["cuda"] = device_info()
    result["cached_batch_generation"] = cached_check
    result["passed"] = result["passed"] and cached_check["passed"]
    write(output / "parity.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in [
                    "model",
                    "revision",
                    "weights",
                    "logits",
                    "selected_log_probs",
                    "greedy_generation",
                    "passed",
                ]
            },
            indent=2,
        ),
        flush=True,
    )
    if not result["passed"]:
        raise AssertionError(f"Qwen3 parity failed; inspect {output / 'parity.json'}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["download", "verify"])
    parser.add_argument("--revision")
    parser.add_argument("--output", default="runs/qwen3-official-parity")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--generation-tokens", type=int, default=16)
    parser.add_argument("--reference-device", choices=["cuda"], default="cuda")
    args = parser.parse_args()
    if args.command == "download":
        download(args.revision)
    else:
        verify(
            args.output,
            args.threads,
            args.generation_tokens,
            reference_device=args.reference_device,
        )


if __name__ == "__main__":
    main()
