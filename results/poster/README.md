# MiniTorch GRPO: poster results

Chart-ready data for Qwen3-0.6B with LoRA on GSM8K. These files contain aggregate results, not weights, raw predictions, or full run logs.

## Correctness and quality

- The [historical warmup25 replay](../replay/warmup25/result.json) passed the strict gates over 20 fixed-rollout updates. A separate L40S preflight passed both strict and functional gates over two controlled updates, with a verified nonzero parameter change on update 2. Neither test establishes that the frameworks agree when sampling independently.
- [Held-out quality](quality.csv): five completed historical runs plus an independent L40S TRL seed 73 replication, **107/256 → 140/256** (41.80% → 54.69%, +12.89 percentage points) after 100 applied updates. The original TRL seed 73 evaluation stopped at 224/256; it is neither imputed nor replaced here. The 256 items come from a frozen held-out portion of the GSM8K training split, not the official test set.

## Framework performance on one L40S

- [Group-size sweep](group-size.csv): at G=8, MiniTorch **13.40** vs TRL **181.96 tokens/s** during generation. FP32, two prompts and G=2/4/8 completions per prompt; 8 rollouts/16 optimizer calls each, seven timed cycles after excluding the first. Actual token counts differ between frameworks.
- [Equal-generated-token budget](equal-token-budget.csv): **16,384 generated tokens** each; observed spans were **3,051.16 vs 290.15 s** (MiniTorch vs TRL). Update counts, trajectories, trained tokens, and timing boundaries differ. Native synchronized cycles and TRL iteration spans include the final untrained tail but exclude setup and evaluation.

## MiniTorch ablations

[Online ablations](online-ablations.csv) are three separate sequential FP32 A/B pairs on one L40S. Each arm completed 16 rollouts and 32 optimizer calls, with the first rollout excluded from timing (15 timed cycles, 16,042 generated tokens per arm). Tokens, rewards, and final LoRA/Adam arrays matched across arms within each pair.

| Change | Generation time reduction | Full measured cycle time reduction |
|---|---:|---:|
| LoRA input reuse | 6.06% | 4.52% |
| RMSNorm fusion | 18.73% | **15.61%** |
| Softmax fusion added to RoPE | 1.55% | **0.40%** |

Reductions are relative to each pair's own baseline; don't add or compound them. The full measured cycle covers generation plus training work, not command startup/evaluation/checkpoint overhead. One sequential pair per optimization does not establish repeated-run performance or model quality gains.

- [Fixed one-step decode](fixed-decode.csv): each change was tested on six live-row/cache-length cases with four paired blocks each. RoPE and softmax each reduced fixed decode latency by roughly 4%; softmax removed 112 GPU kernel launches per decode step in the traced cases. **Direct SGEMM dispatch** passed zero of six latency gates. Percentages are medians of paired reductions, not ratios of the displayed per-arm medians.
- [Decode scaling](decode-scaling.csv): 4/8/16/32 live rows at cache length 162, reusing fixed inputs. These are decode rows, not training prompts; aggregate throughput is rows divided by step time, not online GRPO throughput. B=32 is exploratory (one process per arm).
- **Other negative results:** SwiGLU fusion, skipping a contiguous copy in Linear/LM head, and GPU storage reuse did not show stable whole-model gains.

For the poster, plot held-out accuracy without pooling cohorts, then show generation versus full-cycle reduction side by side. Use the fixed-step softmax result to illustrate why a local speedup need not translate to an equal training speedup.
