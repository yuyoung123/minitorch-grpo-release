"""Isolated FP32/eager GPU inference benchmark: MiniTorch vs Transformers.

python -m scripts.qwen3_benchmark --output runs/qwen3-benchmark
Each backend runs in a fresh process. Outputs: summary.json, summary.csv and
per-backend JSON containing every timed sample and generated token IDs.
"""

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

from evaluation.artifacts import CHECKPOINT_RECORD, file_hash
from evaluation.gpu_measurement import (
    configure_greedy,
    load_token_batch,
    measure,
    memory_sample,
    source_manifest,
)


def write(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def worker(args):
    import numba
    import numpy as np
    from transformers import AutoTokenizer

    numba.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    if args.input_ids_file:
        ids = load_token_batch(args.input_ids_file, args.batch_size)
    else:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = np.array(
            [tokenizer.encode(text, add_special_tokens=False)] * args.batch_size
        )
    mask = np.ones_like(ids)
    positions = np.broadcast_to(np.arange(ids.shape[1]), ids.shape).copy()
    # Fixed decode length gives both backends identical work, even after EOS.
    # -1 cannot be produced by the MiniTorch vocabulary; HF disables EOS explicitly.
    if args.worker == "minitorch":
        from minitorch import Qwen3ForCausalLM
        from minitorch.cupy_ops import array_api, device_info

        cp = array_api()
        sync = cp.cuda.get_current_stream().synchronize
        print("minitorch: loading CUDA model", flush=True)
        model = Qwen3ForCausalLM.from_pretrained(args.checkpoint)

        def forward():
            return model(ids, mask, positions, logits_to_keep=1)

        def generate():
            return model.generate_batch(
                ids, mask, max_new_tokens=args.new_tokens, eos_token_id=-1
            )

        info = device_info()
    else:
        import torch
        from transformers import AutoModelForCausalLM

        if not torch.cuda.is_available():
            raise RuntimeError(
                "Official benchmark requires CUDA PyTorch, not a CPU wheel"
            )
        torch.set_num_threads(args.threads)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print("official: loading CUDA model", flush=True)
        model = (
            AutoModelForCausalLM.from_pretrained(
                args.checkpoint,
                local_files_only=True,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            .to("cuda")
            .eval()
        )
        model.requires_grad_(False)
        inputs = torch.tensor(ids, device="cuda")
        masks = torch.tensor(mask, device="cuda")
        pos = torch.tensor(positions, device="cuda")
        sync = torch.cuda.synchronize

        @torch.inference_mode()
        def forward():
            return model(
                inputs,
                attention_mask=masks,
                position_ids=pos,
                logits_to_keep=1,
                use_cache=False,
            ).logits

        generation_kwargs = configure_greedy(
            model, tokenizer.pad_token_id, args.new_tokens
        )
        effective, _ = model._prepare_generation_config(**generation_kwargs)
        if (
            effective.do_sample
            or effective.eos_token_id is not None
            or effective.num_beams != 1
        ):
            raise AssertionError(
                "Official benchmark must use fixed-length greedy decoding"
            )

        @torch.inference_mode()
        def generate():
            return model.generate(inputs, attention_mask=masks, **generation_kwargs)

        info = {
            "name": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "storage": "device-resident float32",
            "effective_generation_config": effective.to_dict(),
        }

    print(f"{args.worker}: forward warmup and measurements", flush=True)
    forward_time = measure(forward, sync, args.warmup, args.repeats)
    print(f"{args.worker}: generation warmup and measurements", flush=True)
    generation_time = measure(generate, sync, args.warmup, args.repeats)
    tokens = generate()
    sync()
    if args.worker == "official":
        tokens = tokens[:, ids.shape[1] :].cpu().tolist()
    token_count = sum(map(len, tokens))
    if token_count != args.batch_size * args.new_tokens:
        raise AssertionError(
            "Generation did not produce the requested fixed token count"
        )
    del tokens
    gc.collect()
    sync()

    print(f"{args.worker}: allocator peak measurements", flush=True)
    memory = {
        "forward": memory_sample(forward, args.worker, sync),
        "generation": memory_sample(generate, args.worker, sync),
    }
    output = generate()
    sync()
    token_ids = (
        output
        if args.worker == "minitorch"
        else output[:, ids.shape[1] :].cpu().tolist()
    )
    generation_time["effective_tokens"] = token_count
    generation_time["tokens_per_second"] = (
        token_count / generation_time["median_seconds"]
    )
    return {
        "status": "passed",
        "backend": args.worker,
        "device": info,
        "input_ids": ids.tolist(),
        "generated_ids": token_ids,
        "forward": forward_time,
        "generation": generation_time,
        "memory": memory,
        "memory_scope": "Framework tensor allocator only; excludes driver context and external library allocations",
        "versions": {
            name: __import__(name).__version__
            for name in ("numpy", "transformers", "numba")
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint")
    parser.add_argument(
        "--input-ids-file", help="JSON token-ID batch; overrides text input"
    )
    parser.add_argument("--output", default="runs/qwen3-benchmark")
    parser.add_argument(
        "--backend", choices=["both", "minitorch", "official"], default="both"
    )
    parser.add_argument(
        "--prompt",
        default="Explain how to calculate the sum of the first ten integers.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--worker", choices=["minitorch", "official"], help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if (
        min(args.batch_size, args.new_tokens, args.warmup, args.repeats, args.threads)
        < 1
    ):
        parser.error(
            "batch size, new tokens, warmup, repeats and threads must be positive"
        )
    output = Path(args.output)
    if args.worker:
        try:
            result = worker(args)
        except Exception:
            result = {
                "status": "failed",
                "backend": args.worker,
                "error": traceback.format_exc(),
            }
        write(output / f"{args.worker}.json", result)
        if result["status"] == "failed":
            print(result["error"], file=sys.stderr)
            raise SystemExit(1)
        return
    if output.exists() and any(output.iterdir()):
        parser.error("Use a fresh output directory")
    if args.checkpoint is None:
        args.checkpoint = json.loads(CHECKPOINT_RECORD.read_text(encoding="utf-8"))[
            "snapshot"
        ]
    args.checkpoint = str(Path(args.checkpoint).resolve())
    output.mkdir(parents=True, exist_ok=True)
    write(output / "config.json", vars(args))
    results = []
    for backend in (
        ["minitorch", "official"] if args.backend == "both" else [args.backend]
    ):
        log_path = output / f"{backend}.log"
        print(f"Benchmarking {backend} on CUDA; progress log: {log_path}", flush=True)
        command = [
            sys.executable,
            "-m",
            "scripts.qwen3_benchmark",
            "--worker",
            backend,
            "--checkpoint",
            args.checkpoint,
            "--output",
            str(output.resolve()),
            "--prompt",
            args.prompt,
        ]
        for name in ("batch_size", "new_tokens", "warmup", "repeats", "threads"):
            command.extend(["--" + name.replace("_", "-"), str(getattr(args, name))])
        if args.input_ids_file:
            command.extend(
                ["--input-ids-file", str(Path(args.input_ids_file).resolve())]
            )
        environment = dict(
            os.environ,
            TOKENIZERS_PARALLELISM="false",
            NUMBA_NUM_THREADS=str(args.threads),
            OPENBLAS_NUM_THREADS=str(args.threads),
        )
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.run(
                command, env=environment, stdout=log, stderr=subprocess.STDOUT
            )
        path = output / f"{backend}.json"
        result = (
            json.loads(path.read_text(encoding="utf-8"))
            if path.exists()
            else {
                "status": "failed",
                "backend": backend,
                "error": log_path.read_text(encoding="utf-8", errors="replace"),
            }
        )
        if process.returncode:
            result["status"] = "failed"
        results.append(result)
    summary = {
        "benchmark_protocol_version": 2,
        "results": results,
        "passed": all(r["status"] == "passed" for r in results),
        "protocol": "FP32/eager; last-position prefill logits; cached greedy fixed-length decoding; EOS stopping disabled; synchronized wall time; warmup excluded",
        "source_sha256": source_manifest(),
        "checkpoint_sha256": {},
    }
    for path in sorted(Path(args.checkpoint).iterdir()):
        if path.is_file() and (
            path.suffix == ".safetensors" or path.name == "config.json"
        ):
            summary["checkpoint_sha256"][path.name] = file_hash(path)
    if len(results) == 2 and summary["passed"]:
        summary["generated_tokens_match"] = (
            results[0]["generated_ids"] == results[1]["generated_ids"]
        )
    summary["measurement_completed"] = summary["passed"]
    if summary.get("generated_tokens_match") is False:
        summary["passed"] = False
        print(
            "Measurements completed, but generated token IDs differ. Inspect summary.json.",
            flush=True,
        )
    write(output / "summary.json", summary)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "backend",
            "status",
            "forward_median_seconds",
            "generation_median_seconds",
            "tokens_per_second",
            "forward_peak_allocated_bytes",
            "generation_peak_allocated_bytes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            row = {"backend": result["backend"], "status": result["status"]}
            if result["status"] == "passed":
                row.update(
                    forward_median_seconds=result["forward"]["median_seconds"],
                    generation_median_seconds=result["generation"]["median_seconds"],
                    tokens_per_second=result["generation"]["tokens_per_second"],
                    forward_peak_allocated_bytes=result["memory"]["forward"][
                        "peak_allocated_bytes"
                    ],
                    generation_peak_allocated_bytes=result["memory"]["generation"][
                        "peak_allocated_bytes"
                    ],
                )
            writer.writerow(row)
            print(row, flush=True)
    print(f"Results saved to {output.resolve()}", flush=True)
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
