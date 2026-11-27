# Experiment Log and Reproducibility

Every entry below is a run that actually happened. Paths are relative to `patchsprint/`. Planned work is listed under "Running" until it has finished.

## Registry

| ID | Status | What | Results |
| --- | --- | --- | --- |
| E001 | done 2026-10-24 | Trace replay on CanItEdit reference solutions (no model) | `results/upper_bound/` |
| E002 | done 2026-11-27 | Test-harness validation | `results/harness/` |
| E003 | done 2026-11-27 | Exploratory checks: logit precision on MPS, timing stability, pilots | recorded below; scripts not kept |
| E004 | running since 2026-11-27 14:54 | Full CanItEdit benchmark, 1.5B, float16 | `results/bench_1.5b_float16/` |
| E005 | queued behind E004 | float32 control, `plain` and `hybrid_k16` | `results/bench_1.5b_float32/` |

## Common Environment

- Apple M1 Pro, 16 GB, macOS 27.2.1, PyTorch MPS backend. One request at a time.
- Python 3.12.14, torch 2.15.0, transformers 5.24.1, tokenizers 0.23.3.
- Models: `Qwen/Qwen2.5-Coder-1.5B-Instruct` at snapshot `2e1fd397ee46e1388853d2af2c993145b0f1098a`; `Qwen/Qwen2.5-Coder-0.5B-Instruct` at `ea3f2471cf1b1f0db85067f1ef93848e38e88c25` for development checks.
- Data: CanItEdit test split, 105 problems, descriptive instructions.
- Decoding rule and timing protocol: `DECISIONS.md` D007 and D008.

## E001: Trace Replay

- Goal: before running a model, estimate how much of an edited file is copied and how many forward passes a copying proposer could save.
- Method: treat each reference solution as the model output and replay greedy speculative decoding with the Qwen2.5-Coder tokenizer. Command in `README.md` of `patchsprint/`.
- Results (`results/upper_bound/summary.json`): a median of 81% of output tokens are copied from the input in spans of at least 8 tokens. At k = 16, tokens per forward pass are 8.43 for the context oracle, 4.85 for n-gram lookup, 4.05 for the pointer, and 5.07 for the hybrid.
- Limitations: teacher forcing on reference solutions, not model outputs; counts forward passes, not time; pointer parameters were tuned on the same problems.

## E002: Test-Harness Validation

- Goal: confirm that `bench.py` scores an edit correctly before using it on model outputs.
- Command: `.venv/bin/python bench.py --validate-harness --out results/harness`
- Results: 104 of 105 reference solutions pass. `78_llm_inference` fails because it imports `vllm`, which is not installed. 104 of 105 original files fail, as they should. The unedited file of `53_minimax_to_alphabeta` already passes its tests, so that problem cannot tell a correct edit from no edit; the cause was not investigated.
- Consequence: the highest test pass rate reachable in this environment is 104/105. Pass rates are reported over all 105 problems.

## E003: Exploratory Checks

These were short interactive checks. Their scripts were not kept, so the numbers are recorded here in full and are not presented as benchmark results.

**Logit precision.** CanItEdit `1_cipher`, 0.5B model, logits for the token after the first 371 output tokens of the float32 greedy output. Reference: CPU float64, where the top-1 logit leads the top-2 by 0.1007.

| Device, dtype | Path | top-1 minus top-2 | Max abs. error vs. CPU float64 |
| --- | --- | ---: | ---: |
| MPS float32 | full forward, with or without attention mask | 0.1007 | < 0.0001 |
| MPS float32 | cached, 1 token per step | 0.1007 | < 0.0001 |
| MPS float32 | cached, 17 tokens per step | 0.1007 | < 0.0001 |
| MPS float16 | full forward | 0.1094 | 0.0199 |
| MPS float16 | cached, 1 token per step | 0.0938 | 0.0169 |
| MPS float16 | cached, 17 tokens per step | 0.0938 | 0.0186 |
| MPS bfloat16 | full forward | 0.1250 | 0.1409 |
| MPS bfloat16 | cached, 1 token per step | 0.0000 | 0.1870 |
| MPS bfloat16 | cached, 17 tokens per step | 0.1250 | 0.1615 |

Reading: float32 on MPS is accurate on every path. bfloat16 has 8 significand bits, so logits near 18 are spaced 0.125 apart and a 0.10 lead can collapse into a tie. bfloat16 is therefore not used.

**Timing stability.** 0.5B, float32. Three repeats of plain decoding on `1_cipher`: 9.38, 9.30, 9.04 s. Three repeats of `hybrid` (k = 16) on `7_temperature_converter`: 0.90, 0.53, 0.52 s. The first run on a new tensor shape is slower, which led to the two-repeat protocol in D008.

**Pilots.** `plain` and `hybrid_k16`, one repeat.

| Model, dtype | Problems | Plain tok/s | Hybrid tok/s | Speedup (total time) | Token-identical | Test pass rate (both) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B float16 | first 20 | 65.3 | 168.2 | 2.57x | 19/20 | not run |
| 0.5B float32 | first 20 | 46.0 | 145.3 | 3.16x | 20/20 | not run |
| 1.5B float16 | first 10 | 32.4 | 71.1 | 2.19x | 10/10 | 6/10 |
| 1.5B float32 | first 10 | 19.9 | 45.8 | 2.30x | 10/10 | 6/10 |

In the 1.5B float16 pilot the hybrid averaged 3.62 output tokens per forward pass, and a verification pass took about 51 ms against 31 ms for a one-token pass.

## E004: Full Benchmark, float16 (running)

- Goal: measure end-to-end speedup, token equivalence with standard decoding, and hidden-test pass rate for every method on all 105 problems.
- Configurations: `plain`, `hf_greedy`, `hf_pld_k16`, `ngram_k16`, `pointer_k16`, `hybrid_k4`, `hybrid_k8`, `hybrid_k16`, `hybrid_k32`. Two repeats, fastest reported, per-problem random order, seed 0.
- Command:

```bash
.venv/bin/python bench.py --dtype float16 --out results/bench_1.5b_float16 \
  --configs plain hf_greedy hf_pld_k16 ngram_k16 pointer_k16 hybrid_k4 hybrid_k8 hybrid_k16 hybrid_k32
```

- Code state: launched from an uncommitted working tree on top of commit `a12f427`, so `meta.json` records that commit. SHA-256 prefixes at launch: `engine.py` e8644fe858fe1d75, `proposers.py` ad3c955de4259a06, `bench.py` f3d38006dea9764b. The three files were committed unchanged while the run was in progress, in the commit that first adds `patchsprint/engine.py`.
- Results: pending.

## E005: float32 Control (queued)

- Goal: check that any token differences in E004 come from half-precision rounding and not from the decoding logic.
- Command: `.venv/bin/python bench.py --dtype float32 --repeats 1 --configs plain hybrid_k16 --out results/bench_1.5b_float32`
- Results: pending.

## Required Experiment Metadata

- Experiment ID, date, code commit, and uncommitted changes that affect results.
- GPU/CPU, memory, driver, PyTorch, backend, and dependency versions.
- Model and tokenizer IDs/revisions, precision, quantization, template, and stopping rules.
- Task-set version, split, task IDs, input/output lengths, parameters, and randomization conditions.
- Configuration, actual commands, warmup, repetitions, and cold/warm cache policy.
- Baselines, result locations, and failure/timeout counts.
- Conclusions, evidence, limitations, and next steps rather than only the best speedup.

Do not link nonexistent result files or cite them as evidence.

## Experiment Record Template

```text
Experiment ID:
Goal/hypothesis:
Code and environment:
Model/data/configuration:
Execution command:
Warmup and measurement method:
Baselines and fairness:
Correctness results:
Performance results:
Failures and anomalies:
Raw evidence location:
Conclusions and limitations:
```
