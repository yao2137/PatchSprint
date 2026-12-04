# PatchSprint

PatchSprint makes a language model edit code faster without changing what it writes.

When a model edits a file, it usually rewrites the whole file one token at a time, although most of the output is copied from the input. PatchSprint copies the next tokens from the original file as a draft and lets the model check the whole draft in one run. Draft tokens that match the model's own choice are kept, and at the first mismatch the model's own token is used. Every token in the result is still the model's choice, so only the speed changes.

The code is in `patchsprint/`:

| File | Contents |
| --- | --- |
| `engine.py` | The decoding loop: draft, check in one run, keep the matching tokens |
| `proposers.py` | The draft sources, which follow the position of the edit in the original file |
| `app.py` | A web page that edits a Python file and compares the speed with standard decoding |
| `bench.py` | The benchmark: speed, identical output, and hidden-test pass rate on CanItEdit |
| `analysis/` | Scripts that check the benchmark results and draw the figures |
| `tests/` | Tests of the decoding loop, which need no model download |
| `results/` | The measured results behind the numbers below |

## Install

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and about 4 GB of disk space for the model. A GPU is optional: the engine uses CUDA, Apple MPS, or the CPU, in that order.

```bash
git clone https://github.com/yao2137/PatchSprint.git
cd PatchSprint/patchsprint
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
```

## Run

```bash
.venv/bin/python app.py        # then open http://127.0.0.1:7860
```

The first start downloads the model, [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) (about 3.1 GB). Pick an example or paste a Python file, write an instruction, and press **Edit file**. The page shows the changes, the time PatchSprint and standard decoding each took, whether their outputs are identical, and which tokens were copied.

The engine can also be called from Python:

```python
from engine import Editor

editor = Editor()                       # loads the model once
result = editor.edit(open("client.py").read(), "Add a timeout parameter to every request.")
if result.complete:                     # False means the output hit the length limit
    print(result.code)
```

## Test

```bash
.venv/bin/python -m pytest -q tests        # 82 tests, no model download
```

The tests run the decoding loop on a small model with random weights and require its output to equal standard decoding, token for token.

## Results

Measured on the 105 problems of the [CanItEdit](https://huggingface.co/datasets/nuprl/CanItEdit) benchmark with Qwen2.5-Coder-1.5B-Instruct on an Apple M1 Pro laptop. The raw results are in `patchsprint/results/`; the table of all nine measured settings is `results/bench_1.5b_float16/summary.md`.

| Method | Speedup | Output identical to standard decoding | Hidden tests passed |
| --- | ---: | ---: | ---: |
| Standard decoding | 1.00x | reference | 31 of 105 |
| Prompt lookup built into Transformers | 1.92x | 101 of 105 | 31 of 105 |
| PatchSprint, drafts of 16 tokens (default) | 2.91x | 103 of 105 | 31 of 105 |
| PatchSprint, drafts of 32 tokens | 3.31x | 104 of 105 | 31 of 105 |

- No problem became slower. The speedup per problem ranges from 1.05x to 5.47x and is largest when most of the file is copied.
- The few differing outputs come from rounding in 16-bit numbers. With `--dtype float32` all 105 outputs are identical.
- The same 31 edits pass the hidden tests with every method. That rate reflects the small model.

## Reproduce the results

All commands run from `patchsprint/`. The repository already contains the results of these runs, so the commands below write to new folders.

```bash
bash scripts/download_data.sh                        # CanItEdit and the tokenizer

# Share of each reference solution that can be copied from the original file (no model needed)
.venv/bin/python analysis/copy_upper_bound.py \
  --data data/raw/canitedit/test-00000-of-00001.parquet \
  --tokenizer data/raw/qwen2.5-coder-tokenizer/tokenizer.json --out results/rerun_upper_bound

# Check the test setup: reference solutions should pass the hidden tests, unedited files should fail
.venv/bin/python bench.py --validate-harness --out results/rerun_harness

# The benchmark, and a 32-bit control run for the comparison of outputs
.venv/bin/python bench.py --dtype float16 --out results/rerun_float16 \
  --configs plain hf_greedy hf_pld_k16 ngram_k16 pointer_k16 hybrid_k4 hybrid_k8 hybrid_k16 hybrid_k32
.venv/bin/python bench.py --dtype float32 --repeats 1 --out results/rerun_float32 \
  --configs plain hybrid_k16

# Checks and figures
.venv/bin/python analysis/check_replay.py --results results/rerun_float16
.venv/bin/python analysis/near_ties.py --results results/rerun_float16 --control results/rerun_float32
.venv/bin/python analysis/plot_bench.py --results results/rerun_float16 \
  --sim results/rerun_upper_bound/summary.json
```

- On the M1 Pro the main run takes about three hours and the control run about 45 minutes. An interrupted run resumes where it stopped. Add `--limit 5` for a quick run on the first five problems.
- `bench.py` executes model-generated Python in a separate process to run the hidden tests. Pass `--skip-tests` to avoid that.
- One problem, `78_llm_inference`, needs the `vllm` package for its tests, which is not installed here, so 104 of the 105 reference solutions pass.
- Speed depends on the machine. The identical-output counts can differ by a few problems on other hardware in 16-bit numbers.

