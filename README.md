# PatchSprint

Faster LLM code editing with the same output: PatchSprint drafts the next tokens from the original file and lets the model verify a whole draft in one forward pass.

When a language model edits a file, it usually writes the complete file again, although most of it is copied from the input. Ordinary decoding spends one forward pass per token on those copied lines. PatchSprint keeps a pointer into the original file, proposes the tokens that come next, and commits only the tokens the model itself would have chosen. The proposer changes speed, never the result.

![PatchSprint application after an edit: both timings, the speedup, the identity check, and the diff](patchsprint/results/demo/shot_app.png)

## What Is Here

| Path | Contents |
| --- | --- |
| `patchsprint/engine.py` | Greedy speculative decoding loop on Hugging Face Transformers, prompt format, stop rule |
| `patchsprint/proposers.py` | Draft sources: n-gram lookup, alignment pointer, and the hybrid of both |
| `patchsprint/app.py` | Gradio demo: edit a file, see the diff, and compare against standard decoding |
| `patchsprint/bench.py` | CanItEdit benchmark: speed, token equivalence, and hidden-test pass rate |
| `patchsprint/analysis/` | Trace-replay study from the proposal and the figure scripts |
| `patchsprint/tests/` | Decoding correctness tests on a small random model, and replay tests |
| `docs/` | Status, decisions, experiment log, and AI usage records |
| `proposal/` | The course proposal |
| `report/` | LaTeX sources of the final report; every number is generated from the result files |
| `presentation/` | Script that builds the slide deck (`build_slides.js`) and its charts (`make_charts.py`) |

## Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/) for the environment.
- About 4 GB of free disk space for the model weights. On the 16 GB development machine the benchmark process used roughly 7 GB of memory.
- A GPU is optional. The engine picks CUDA, then Apple MPS, then the CPU. Everything here was developed and measured on an Apple M1 Pro with 16 GB.

## Installation

```bash
git clone https://github.com/yao2137/PatchSprint.git
cd PatchSprint/patchsprint                      # all commands below run from this directory
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q tests             # optional check: 82 tests, no model download
```

## Usage

### Web application

```bash
.venv/bin/python app.py                         # then open http://127.0.0.1:7860
```

The first start downloads Qwen2.5-Coder-1.5B-Instruct (about 3.1 GB). Pick an example or paste a Python file, write an instruction, and press **Edit file**. The page shows:

- the diff between the original and the edited file,
- the time of PatchSprint and of standard decoding, and whether both outputs are identical,
- the edited file with every token marked as copied from the original or written by the model.

The file editor accepts any Python file, typed or pasted. **Continue with the edited file** loads the result as the new original and clears the instruction, so several edits can be applied in a row. It refuses if the last output was incomplete or if the original was changed by hand after the edit was generated.

Options: `--model <hub id>`, `--dtype float16|float32`, `--device cuda|mps|cpu`, `--port <n>`.

### From Python

```python
from engine import Editor

editor = Editor()                               # loads the model once
result = editor.edit(open("client.py").read(), "Add a timeout parameter to every request.",
                     method="hybrid", k=16)     # method: plain, ngram, pointer, or hybrid
if result.complete:                             # False means the output hit the length limit
    print(result.code)
print(result.seconds, result.forward_passes, result.accepted)
```

### Benchmark

```bash
bash scripts/download_data.sh                   # CanItEdit and the tokenizer
.venv/bin/python bench.py --validate-harness --out results/harness
.venv/bin/python bench.py --dtype float16 --out results/bench_1.5b_float16 \
  --configs plain hf_greedy hf_pld_k16 ngram_k16 pointer_k16 hybrid_k4 hybrid_k8 hybrid_k16 hybrid_k32
.venv/bin/python bench.py --dtype float32 --repeats 1 --out results/bench_1.5b_float32 \
  --configs plain hybrid_k16                    # control: is the output identical without rounding?
.venv/bin/python analysis/check_replay.py --results results/bench_1.5b_float16
.venv/bin/python analysis/near_ties.py --results results/bench_1.5b_float16 \
  --control results/bench_1.5b_float32
.venv/bin/python analysis/plot_bench.py --results results/bench_1.5b_float16 \
  --sim results/upper_bound/summary.json
```

On the M1 Pro the float16 run takes about three hours and the float32 control about 45 minutes. A run resumes where it stopped if interrupted. `bench.py` executes model-generated Python in a subprocess to run the CanItEdit tests; pass `--skip-tests` to avoid that.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| The first start seems to hang | The model is being downloaded. Unauthenticated downloads from the Hugging Face Hub are rate limited; setting the `HF_TOKEN` environment variable speeds them up. |
| The page reports "output differs" | In half precision a verification pass and a one-token pass can round differently at a near-tie. Start with `--dtype float32` for exact agreement; it is slower overall. |
| The first edit of a file is slower than the next ones | The backend compiles each new tensor shape once. Run the edit once before timing or recording it. |
| The machine runs out of memory or starts swapping | Use the smaller model: `--model Qwen/Qwen2.5-Coder-0.5B-Instruct`. |
| "Address already in use" | Another process holds the port. Choose a different one with `--port 7861`. |
| "Files that contain ``` are not supported" | The closing code fence marks the end of the edited file, so a file with a triple backtick cannot be edited. |
| Errors from `transformers` after changing its version | The engine targets the key/value-cache API of Transformers 5.24 (the `cache=` argument, and `crop` with a negative count). Other versions are untested; install the pinned versions from `requirements.txt`. |
| `78_llm_inference` fails in the benchmark | Its tests import `vllm`, which is not installed here. The highest reachable pass rate is 104/105. |

## How It Works

1. The prompt holds the original file and the instruction. The assistant turn already opens a Python code block, so the first generated token is the first token of the edited file.
2. Each step, a proposer drafts up to `k` tokens that may come next.
3. One forward pass scores the last committed token and all draft tokens. The longest draft prefix that equals the model's own greedy choices is accepted, and the model contributes one more token: a correction if the draft was wrong, a bonus token if it was fully right.
4. Key/value cache entries of rejected draft tokens are removed, and the loop continues until the code block closes.

A step therefore commits between 1 and `k + 1` tokens for the price of one forward pass.

| Proposer | How it drafts |
| --- | --- |
| `ngram` | Stateless lookup: finds the longest recent n-gram (n = 2 to 5) earlier in the source or output and proposes what followed it. Same idea as prompt lookup decoding. |
| `pointer` | Keeps an alignment pointer into the source file. While the model copies, it proposes the next source tokens. After a rejection it waits until the output matches the source again and resumes from there. |
| `hybrid` | The pointer, with n-gram lookup as a fallback while the pointer has no position. This is the default. |

## Results

Qwen2.5-Coder-1.5B-Instruct, float16, Apple M1 Pro, all 105 CanItEdit problems, one request at a time. Times are end to end and include processing the prompt; each configuration ran twice per problem and the faster run counts. Full record: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), experiment E004.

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

![End-to-end speedup by method](patchsprint/results/bench_1.5b_float16/fig_speedup.png)

- `plain` is standard greedy decoding in this engine. `hf_greedy` is the same decoding through `transformers` `generate`: identical tokens on every problem, at the same speed.
- `hf_pld` is the prompt lookup decoding built into `transformers`. `ngram`, `pointer`, and `hybrid` are the proposers of this repository; the suffix is the draft budget `k`.
- Token differences occur in four problems, each at one fixed position: half-precision rounding at a near-tie (float32 logit gaps of 0.001 to 0.024). In the float32 control run, `hybrid_k16` is identical to `plain` on 105/105 problems. No test result changes.
- 31 of 105 edits pass the hidden tests with every method. That number describes the 1.5B model; the decoding method leaves it unchanged.
- A decoding pass with drafts takes about twice as long as a one-token pass on this hardware (55 ms against 28 ms), so the speedup is smaller than the saving in forward passes.

## Correctness

- The decoding loop is tested on a small random-weight model for full, partial, and zero acceptance, random drafts, stop tokens inside accepted drafts, length limits, and the cache-length invariant. Six deliberately injected bugs (for example, skipping the cache rollback) are each caught by these tests.
- Standard decoding in the PatchSprint loop is compared against `transformers` `generate` as an independent implementation.
- Token equivalence and functional correctness are reported separately: the first compares token ids with standard decoding, the second runs each problem's hidden tests.

## Limitations

- One request at a time, greedy decoding only, Python files only.
- Results come from one 1.5B model on one laptop GPU, one request at a time. The model itself solves only 31 of the 105 benchmark problems. The proposal's 7B model, B200 GPU, vLLM integration, and concurrency study were not carried out.
- In half precision, a batched verification pass and a one-token pass can round differently, so outputs can diverge at near-ties: 2 of 105 problems for the default configuration in float16, none in float32.
- A file that contains a triple backtick cannot be edited, because the closing code fence ends the output.
- The pointer's parameters were chosen while looking at CanItEdit, and no held-out task set has been evaluated.

## Data and Models

- CanItEdit benchmark: F. Cassano et al., "Can It Edit? Evaluating the Ability of Large Language Models to Follow Code Editing Instructions," arXiv:2312.12450. MIT license. https://huggingface.co/datasets/nuprl/CanItEdit
- Qwen2.5-Coder: B. Hui et al., "Qwen2.5-Coder Technical Report," arXiv:2409.12186. https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct
- Speculative decoding: Y. Leviathan, M. Kalman, and Y. Matias, "Fast Inference from Transformers via Speculative Decoding," ICML 2023.
- Prompt lookup decoding: A. Saxena, https://github.com/apoorvumang/prompt-lookup-decoding

Model weights and datasets are downloaded at run time and are not part of this repository.

## Project Documents

- [Status](docs/STATUS.md): what is implemented and verified.
- [Decisions](docs/DECISIONS.md): scope, decoding rule, and timing protocol.
- [Experiments](docs/EXPERIMENTS.md): configurations, results, and limitations of every run.
- [AI usage](docs/AI_USAGE.md): records of AI assistance, required by the course.
- [Project context](docs/PROJECT_CONTEXT.md): the original long-form design brief, kept in its original language. Its scope is wider than what was built; `docs/DECISIONS.md` D006 records the reduction.

A code license has not been selected yet.
