# Experiment Log and Reproducibility

Every entry below is a run that actually happened. Paths are relative to `patchsprint/`. Planned work is listed under "Running" until it has finished.

## Registry

| ID | Status | What | Results |
| --- | --- | --- | --- |
| E001 | done 2026-10-24 | Trace replay on CanItEdit reference solutions (no model) | `results/upper_bound/` |
| E002 | done 2026-11-27 | Test-harness validation | `results/harness/` |
| E003 | done 2026-11-27 | Exploratory checks: logit precision on MPS, timing stability, pilots | recorded below; scripts not kept |
| E004 | done 2026-11-27 (14:54 to 18:00) | Full CanItEdit benchmark, 1.5B, float16 | `results/bench_1.5b_float16/` |
| E005 | done 2026-11-27 (18:00 to 18:46) | float32 control, `plain` and `hybrid_k16` | `results/bench_1.5b_float32/` |
| E006 | done 2026-11-27 | Near-tie check at the positions where float16 outputs differ | `results/bench_1.5b_float16/near_ties.json` |

## Common Environment

- Apple M1 Pro, 16 GB, macOS 27.2.1, PyTorch MPS backend. One request at a time.
- Python 3.12.14, torch 2.15.0, transformers 5.24.1, tokenizers 0.23.3.
- Models: `Qwen/Qwen2.5-Coder-1.5B-Instruct` at snapshot `2e1fd397ee46e1388853d2af2c993145b0f1098a`; `Qwen/Qwen2.5-Coder-0.5B-Instruct` at `ea3f2471cf1b1f0db85067f1ef93848e38e88c25` for development checks.
- Data: CanItEdit test split, 105 problems, descriptive instructions.
- Decoding rule, timing protocol, and precision: `DECISIONS.md` D007, D008, and D009.
- `meta.json` of E004 and E005 has `model_commit: null`, because the lookup used at the time returned nothing; the snapshot is the one named above. `bench.py` now reads the revision from the local cache.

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

## E004: Full Benchmark, float16

- Goal: measure end-to-end speedup, token equivalence with standard decoding, and hidden-test pass rate for every method on all 105 problems.
- Configurations: `plain`, `hf_greedy`, `hf_pld_k16`, `ngram_k16`, `pointer_k16`, `hybrid_k4`, `hybrid_k8`, `hybrid_k16`, `hybrid_k32`. Two repeats, fastest reported, per-problem random order, seed 0.
- Command:

```bash
.venv/bin/python bench.py --dtype float16 --out results/bench_1.5b_float16 \
  --configs plain hf_greedy hf_pld_k16 ngram_k16 pointer_k16 hybrid_k4 hybrid_k8 hybrid_k16 hybrid_k32
```

- Code state: launched from an uncommitted working tree on top of commit `a12f427`, so `meta.json` records that commit. SHA-256 prefixes at launch: `engine.py` e8644fe858fe1d75, `proposers.py` ad3c955de4259a06, `bench.py` f3d38006dea9764b. The three files were committed unchanged while the run was in progress, in the commit that first adds `patchsprint/engine.py`.
- Results (`summary.json`, `summary.md`, `runs.csv`; raw outputs in `runs.jsonl`). All 945 runs finished; no output hit the length limit; both repeats of every run produced the same tokens.

| Configuration | Tokens/s | Speedup, total time | Speedup, median problem | Tokens per forward pass | Draft acceptance | Token-identical to `plain` | Hidden tests passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hf_greedy` | 33.4 | 0.98x | 0.99x | n/a | n/a | 105/105 | 31/105 |
| `plain` | 33.9 | 1.00x | 1.00x | 1.00 | n/a | 105/105 | 31/105 |
| `hf_pld_k16` | 65.0 | 1.92x | 2.05x | n/a | n/a | 101/105 | 31/105 |
| `hybrid_k4` | 75.2 | 2.22x | 2.26x | 3.50 | 86% | 104/105 | 31/105 |
| `hybrid_k8` | 75.7 | 2.24x | 2.30x | 4.82 | 76% | 103/105 | 31/105 |
| `ngram_k16` | 93.2 | 2.76x | 2.77x | 5.79 | 57% | 102/105 | 31/105 |
| `hybrid_k16` | 98.6 | 2.91x | 2.99x | 6.12 | 62% | 103/105 | 31/105 |
| `pointer_k16` | 101.8 | 3.01x | 3.09x | 5.16 | 80% | 103/105 | 31/105 |
| `hybrid_k32` | 112.0 | 3.31x | 3.34x | 7.18 | 45% | 104/105 | 31/105 |

- Baseline check: `plain` and `hf_greedy` produce identical tokens on 105/105 problems at the same speed, so the engine's standard decoding is not a slow reference.
- Token equivalence: differences from `plain` occur in four problems (`45_double_consonant`, `98_encoder_decoder_dataset`, `99_secondary_keys`, `111_coprime_euler`), each at one fixed token position shared by several configurations (189, 466, 269, 231). E005 tests whether these are rounding effects.
- Functional correctness: 31/105 edits pass the hidden tests with every configuration, and the set of passing problems is the same for all nine. In 8 problems the model returned the file unchanged. The pass rate is a property of the 1.5B model.
- Cost of verification: mean decoding pass after prefill is 28 ms for `plain`, 43 ms for `hybrid_k4`, 58 ms for `hybrid_k8`, 55 ms for `hybrid_k16`, 57 ms for `hybrid_k32`, and 45 ms for `pointer_k16`. The pass time is roughly flat between 8 and 32 draft tokens.
- Cross-check (`analysis/check_replay.py`, output in `replay_check.json` and `alignment.json`): replaying each proposer on the model's own output reproduces the engine's forward passes, drafted tokens, and accepted tokens in 630/630 runs. 84.5% of the model's output tokens align with the original file, against 80.3% for the reference solutions.
- By kind of change (`hybrid_k16`, total-time speedup): corrective 3.55x, perfective 2.86x, adaptive 2.58x.
- Limitations: one model, one device, one request at a time; the pointer's parameters were tuned on this benchmark; `pointer` and `ngram` were measured at k = 16 only; `meta.json` records commit `a12f427` because the code was committed during the run (hashes above).
- Figures: `fig_speedup.png`, `fig_per_problem.png`, `fig_k_sweep.png` from `analysis/plot_bench.py`.

## E005: float32 Control

- Goal: check that the token differences in E004 come from half-precision rounding and not from the decoding logic.
- Command: `.venv/bin/python bench.py --dtype float32 --repeats 1 --configs plain hybrid_k16 --out results/bench_1.5b_float32`
- Code state: commit `af49741` (recorded in `meta.json`); `engine.py`, `proposers.py`, and `bench.py` are unchanged since E004.
- Results: `hybrid_k16` is token-identical to `plain` on 105/105 problems. `plain` runs at 20.0 tokens/s and `hybrid_k16` at 53.3 tokens/s, a total-time speedup of 2.66x (median 2.76x). 31/105 edits pass the hidden tests with both.
- Limitation: one run per configuration, so the timings are less precise than in E004.

## E006: Near-Tie Check

- Goal: decide whether the four differing positions of E004 are near-ties.
- Command: `.venv/bin/python analysis/near_ties.py --results results/bench_1.5b_float16 --control results/bench_1.5b_float32`
- Method: for each problem with a differing output, take the first differing position and compute, in float32 on the same device, the logits of the two tokens that were chosen there.
- Results (`near_ties.json`):

| Problem | Position | Standard decoding, float16 | Other outputs | float32 logit difference |
| --- | ---: | --- | --- | ---: |
| `45_double_consonant` | 189 | ` conson` | ` substring` | 0.002 |
| `98_encoder_decoder_dataset` | 466 | ` #` | ` input` | 0.001 |
| `99_secondary_keys` | 269 | `.get` | `.primary` | 0.024 |
| `111_coprime_euler` | 231 | `,` | ` *` | 0.016 |

- All four differences are within the float16 error of about 0.02 measured in E003. Standard decoding in float32 (E005) differs from standard decoding in float16 (E004) in exactly these four problems, and at each position it chooses the token in the column "Other outputs". At these positions the float16 reference itself is the one that departs from the higher-precision result.
- Conclusion: the differences in E004 are numerical. Limitation: only the first differing position of each problem was examined.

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
