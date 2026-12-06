# MiniTorch GRPO

A compact source release for the CMU 11-868 MiniTorch GRPO project. The native
runner implements Qwen3-0.6B, LoRA/AdamW, grouped rollout, and GRPO training in
MiniTorch. It uses CuPy/CUDA for GPU work and Transformers for tokenization.
The `trl_reference/` package contains the PyTorch, Transformers, PEFT, and
TRL 0.26.0 reference. Both runners use the shared GSM8K scoring rules in
[`evaluation/gsm8k_protocol.py`](evaluation/gsm8k_protocol.py).

This distribution is derived from the `yuyoung123/minitorch-grpo` project.
The core MiniTorch tensor, module, and autograd foundation comes from the
course project. Qwen3, CuPy integration, native GRPO, and the matching validation
code are project additions. This snapshot has no repository-level LICENSE.
Confirm the course and project code redistribution terms before public release.
The model and dataset are obtained separately from their original publishers.

## Repository layout

- [`minitorch/`](minitorch/__init__.py): MiniTorch tensor/autodiff core,
  CuPy CUDA backend (`cupy_ops.py`), Qwen3-0.6B (`qwen3.py`, `modules_qwen3.py`),
  LoRA/AdamW (`lora.py`), and native GRPO (`grpo.py`, `grpo_training.py`,
  `grpo_checkpoint.py`).
- [`trl_reference/`](trl_reference/__init__.py): PyTorch/Transformers/PEFT/TRL
  reference runner (`run.py`), dataset preparation, contract capture, and
  profiling.
- [`evaluation/`](evaluation/__init__.py): Shared GSM8K prompt/scoring rules
  (`gsm8k_protocol.py`, `gsm8k.py`), answer audit, baseline reuse, parity, and
  replay metrics.
- [`scripts/`](scripts/): CLI entry points for CUDA verification, checkpoint
  download/parity, native GRPO training/evaluation, controlled replay, answer
  audit, and inference benchmarking.
- [`configs/`](configs/): JSON configs for TRL runs (`smoke.json` for CUDA, `local.json`
  for CPU, and `reference-fp32-matched*.json` for matched FP32
  runs).
- [`results/`](results/): Archived tiny-milestone, replay, quality, checkpoint
  manifest, and poster-table artifacts.
- [`tests/`](tests/): Offline unit/contract/TRL-objective tests and CUDA/CuPy
  Qwen3/GRPO integration tests.
- [`pyproject.toml`](pyproject.toml): Ruff lint/format and pytest configuration.

## Setup

Run commands from this directory. Use Python 3.11 or 3.12 and an NVIDIA GPU
with a CUDA 12-compatible installation. If needed, install the PyTorch 2.9.1
CUDA wheel for your platform from the
[PyTorch installation archive](https://pytorch.org/get-started/previous-versions/)
before installing the project requirements.

```bash
python -m pip install -r requirements.qwen3.txt -r requirements.txt
python -m scripts.check_cuda
python -m trl_reference.run doctor
```

Download the pinned Qwen3 snapshot and prepare the deterministic GSM8K
train/validation split. Data preparation resolves and records the dataset
revision. The historical model and data hashes are recorded in
[the checkpoint manifest](results/qwen3-0.6b-checkpoint.json) and
[the archived data manifest](results/quality/trl-seed42/data_manifest.json).

```bash
REV=c1899de289a04d12100db370d81485cdf75e47ca
python -m scripts.qwen3_validate download --revision "$REV"
CKPT=".cache/checkpoints/qwen3-0.6b-$REV"
python -m trl_reference.run prepare --config configs/reference-fp32-matched.json --data data/gsm8k
```

## Native training and held-out evaluation

The training example uses seed 42, B=2, G=4, a 512-token cap, rank 16,
alpha 32, two updates per rollout, and a 25-step warmup. The separate
evaluation command extends the training preview to the same 256 held-out items.

```bash
python -m scripts.native_grpo_train --checkpoint "$CKPT" \
  --output runs/native-seed42 --rollouts 50 --seed 42 --eval-limit 32
python -m scripts.native_grpo_evaluate --run runs/native-seed42 \
  --output runs/native-seed42-val256 --limit 256
```

The matching TRL training run copies the initial adapter from the native run.
Use the seed-specific JSON configs and corresponding native checkpoint for
seeds 71 and 73 (`configs/reference-fp32-matched-seed71.json` and
`configs/reference-fp32-matched-seed73.json`).

```bash
python -m trl_reference.run train --config configs/reference-fp32-matched.json \
  --data data/gsm8k --model-snapshot "$CKPT" \
  --initial-native-checkpoint runs/native-seed42/checkpoint-00000.npz \
  --output runs/trl-seed42
```

## Implementation validation

The full test suite requires CUDA and CuPy. Five test modules run entirely on
CPU: `tests/test_answer_audit.py`, `tests/test_baseline_reuse.py`,
`tests/test_contract.py`, `tests/test_core.py`, and `tests/test_objective.py`.

```bash
python -m pytest -q tests/
python -m scripts.grpo_tiny_milestone --output runs/tiny-parity
python -m scripts.qwen3_validate verify --output runs/qwen3-parity
```

For a fresh 20-update fixed-rollout comparison, pass the completed native
training directory to `--run`, as shown below. That directory must contain
`contract.json`, the matching `checkpoint-00000.npz`, and
`rollout-00000.json` through `rollout-00009.json`. The checkpoint path in the
contract must point to the matching local model snapshot. Use new, separate
directories for `--output` and `--artifacts`.

For exact historical replay, supply the original run contract and step-zero
checkpoint as external artifacts, along with the matching model snapshot.
`results/replay/inputs/` contains the ten historical rollouts and their
manifest. Use it to inspect or verify those inputs. Pass a complete run
directory to `--run`.

```bash
python -m scripts.grpo_controlled_replay --run runs/native-seed42 \
  --output runs/replay-warmup25 --artifacts runs/replay-warmup25-arrays \
  --steps 20 --warmup-steps 25 --lr 5e-6
```

The constant-LR diagnostic uses the same inputs and fresh output directories.
The script exits with status 1 when a numerical gate fails. The historical
constant-LR run completed all 20 steps, with one strict coordinate failure
per step. If this diagnostic exits 1, inspect its `result.json` before
comparing. The comparison command consumes the per-step JSON files from both
runs.

```bash
python -m scripts.grpo_controlled_replay --run runs/native-seed42 \
  --output runs/replay-constant --artifacts runs/replay-constant-arrays \
  --steps 20 --warmup-steps 0 --lr 5e-6

python -m scripts.grpo_replay_report --warmup runs/replay-warmup25 \
  --constant runs/replay-constant --output runs/replay-comparison
```

Run clean-room scoring of the bundled native predictions or benchmark current
Qwen3 generation on one GPU:

```bash
python -m scripts.grpo_answer_audit \
  --before results/quality/native-seed42/before.jsonl \
  --after results/quality/native-seed42/after.jsonl --output runs/answer-audit
python -m scripts.qwen3_benchmark --checkpoint "$CKPT" \
  --output runs/qwen3-generation-benchmark
```

The answer audit automatically categorizes numeric correctness and output
format. The archived manually reviewed comparison also resolves flagged items.

## Archived results

- [Poster data and measurement scopes](results/poster/README.md) contain the
  six CSVs for quality, throughput, decoding, and ablations. The generation
  benchmark above is a separate check. The original poster performance runs
  used their recorded experiment-specific configurations.
- [Tiny two-update result](results/tiny/result.json) records two nonzero
  parameter updates compared against actual TRL loss and the reference
  gradients, parameters, and optimizer state.
- [Qwen3-0.6B replay](results/replay/comparison/step-table.md) shows both
  schedules. Warmup25 passed 20/20 strict and functional checks. The
  constant-LR case kept a strict coordinate failure. The
  [archived replay criteria](results/replay/warmup25/criteria.json)
  specify the protocol and numerical thresholds.
- [Native seed 42](results/quality/native-seed42/summary.json) and
  [matched TRL seed 42](results/quality/trl-seed42/summary.json) each went
  from 107/256 to 145/256 strict correct on the held-out split after
  free-sampling training. Their paired predictions and
  [format/numeric review](results/quality/trl-seed42/comparison.json) are
  included.

These results were archived with their original experiment settings. The
release source is for fresh runs. The source hashes and paths embedded in
archived results identify the source used for those experiments. Resume an
older native run with the original source recorded in its contract. Model
weights, adapter checkpoints, prepared data, and full GPU traces are kept
outside the package.
