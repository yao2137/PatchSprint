# PatchSprint

Faster LLM code editing with the same output: PatchSprint drafts the next tokens from the original file and lets the model verify a whole draft in one forward pass.

When a language model edits a file, it usually writes the complete file again, although most of it is copied from the input. Ordinary decoding spends one forward pass per token on those copied lines. PatchSprint keeps a pointer into the original file, proposes the tokens that come next, and commits only the tokens the model itself would have chosen. The proposer changes speed, never the result.

![PatchSprint demo: timing cards and the diff of an edit](patchsprint/results/demo/demo_diff.png)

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

## Quick Start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). A GPU is optional; the code picks CUDA, then Apple MPS, then CPU. All commands run from `patchsprint/`.

```bash
cd patchsprint
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt

# Demo. The first start downloads Qwen2.5-Coder-1.5B-Instruct (about 3.1 GB).
.venv/bin/python app.py
```

Open http://127.0.0.1:7860, pick an example or paste a Python file, write an instruction, and press **Edit file**. The page shows the diff, the edited file, the time of both decoding methods, and which tokens were copied.

```bash
# Tests (no model download needed)
.venv/bin/python -m pytest -q tests

# Benchmark
bash scripts/download_data.sh
.venv/bin/python bench.py --validate-harness --out results/harness
.venv/bin/python bench.py --out results/bench_1.5b_float16 --dtype float16 \
  --configs plain hf_greedy hf_pld_k16 ngram_k16 pointer_k16 hybrid_k4 hybrid_k8 hybrid_k16 hybrid_k32
.venv/bin/python analysis/plot_bench.py --results results/bench_1.5b_float16 \
  --sim results/upper_bound/summary.json
```

`bench.py` executes model-generated Python in a subprocess to run the CanItEdit tests. Pass `--skip-tests` to avoid that.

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

The full benchmark is recorded in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). Summary tables and figures are added here when a run finishes; this section never reports numbers from runs that did not complete.

## Correctness

- The decoding loop is tested on a small random-weight model for full, partial, and zero acceptance, random drafts, stop tokens inside accepted drafts, length limits, and the cache-length invariant. Six deliberately injected bugs (for example, skipping the cache rollback) are each caught by these tests.
- Standard decoding in the PatchSprint loop is compared against `transformers` `generate` as an independent implementation.
- Token equivalence and functional correctness are reported separately: the first compares token ids with standard decoding, the second runs each problem's hidden tests.

## Limitations

- One request at a time, greedy decoding only, Python files only.
- Results come from one 1.5B model on one laptop GPU. The proposal's 7B model, B200 GPU, vLLM integration, and concurrency study were not carried out.
- In half precision, a batched verification pass and a one-token pass can round differently, so outputs can diverge at near-ties. The experiment log quantifies this.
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
