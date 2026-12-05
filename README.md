# PatchSprint

**LLM code edits about 3x faster, with the same output.**

![The PatchSprint web page after an edit: both times, the speedup, the identical-output check, and the changes](assets/demo.png)

When a language model edits a file, it usually rewrites the whole file one token at a time, although most of the output is copied from the input: a median of 81% on the CanItEdit benchmark. PatchSprint copies the next tokens from the original file as a draft and lets the model check the whole draft in one forward pass. Draft tokens that match the model's own choice are kept, and at the first mismatch the model's own token is used. Every token in the result is still the model's greedy choice, so the output does not change. Only the number of forward passes does.

| Method | Speedup | Output identical to standard decoding | Hidden tests passed |
| --- | ---: | ---: | ---: |
| Standard decoding | 1.00x | reference | 31 of 105 |
| Prompt lookup built into Transformers | 1.92x | 101 of 105 | 31 of 105 |
| **PatchSprint**, drafts of 16 tokens (default) | **2.91x** | 103 of 105 | 31 of 105 |
| **PatchSprint**, drafts of 32 tokens | **3.31x** | 104 of 105 | 31 of 105 |

All 105 CanItEdit problems, Qwen2.5-Coder-1.5B-Instruct, Apple M1 Pro laptop. See [Results](#results) for what these numbers do and do not show.

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and about 4 GB of disk space for the model. A GPU is optional: the engine uses CUDA, Apple MPS, or the CPU, in that order.

```bash
git clone https://github.com/yao2137/PatchSprint.git
cd PatchSprint/patchsprint
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python app.py        # then open http://127.0.0.1:7860
```

The first start downloads the model, [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) (about 3.1 GB). Pick an example or paste a Python file, write an instruction, and press **Edit file**. The page runs PatchSprint and standard decoding with the same model and shows the changes, both times, whether the two outputs are identical, and which tokens were copied.

## How it works

1. The prompt holds the original file and the instruction. The model's answer starts inside a code block, so its first token is the first token of the edited file.
2. A proposer copies up to `k` tokens from the original file as a draft, starting where the edit currently stands.
3. One forward pass reads the last committed token and the whole draft. A language model returns a prediction at every input position, so this pass yields the model's own choice at each draft position.
4. The draft is accepted up to the first position where it differs from the model's choice. There the model's own token is committed, and the cache entries of the rejected draft tokens are removed.

One pass, with a draft copied from `def __init__(self, base_url):` while the model is adding a parameter:

| Token fed to the model | Model's choice for the next token | Draft says | Result |
| --- | --- | --- | --- |
| `,` (last committed) | `base_url` | `base_url` | match, kept |
| `base_url` (draft) | `,` | `)` | mismatch, the model's `,` is committed |
| `)` (draft) | discarded | | computed after a wrong token |

A pass commits between 1 and `k + 1` tokens. When the model starts to write new code, the proposer stops copying, waits until the output matches the original file again, and resumes from that place.

A pass with a draft is not free: on this hardware it takes about 55 ms, against 28 ms for a pass with one token. The 6.1 tokens that a pass commits on average therefore become a speedup of about 3.

| File | Contents |
| --- | --- |
| `engine.py` | The decoding loop, about 240 lines |
| `proposers.py` | The draft sources: n-gram lookup, a pointer that follows the edit, and the hybrid of both (default) |
| `app.py` | The web page |
| `bench.py` | The benchmark: speed, identical output, and hidden-test pass rate on CanItEdit |
| `analysis/` | Scripts that check the benchmark results and draw the figures |
| `tests/` | Tests of the decoding loop, which need no model download |
| `results/` | The measured results behind the numbers on this page |

## Use it from Python

```python
from engine import Editor

editor = Editor()                       # loads the model once
result = editor.edit(open("client.py").read(), "Add a timeout parameter to every request.")
if result.complete:                     # False means the output hit the length limit
    print(result.code)
```

## Results

- **Speed.** No problem became slower. The speedup per problem ranges from 1.05x to 5.47x and is largest when most of the file is copied.
- **Same output.** The few differing outputs come from rounding in 16-bit numbers at positions where two candidate tokens score almost the same. With `--dtype float32` all 105 outputs are identical.
- **Correctness of the edits.** The same 31 edits pass the hidden tests with every method. That rate reflects the small model. PatchSprint changes how long an edit takes and leaves its quality as it is.
- **Baseline.** Standard decoding in this engine produces the same tokens as `generate` in Transformers on all 105 problems, at the same speed. Both run without the repetition penalty that the model's default settings apply.

The raw results are in `patchsprint/results/`. The table of all nine measured settings is `results/bench_1.5b_float16/summary.md`.

## Tests

```bash
.venv/bin/python -m pytest -q tests        # 82 tests, no model download
```

The tests run the decoding loop on a small model with random weights and require its output to equal standard decoding, token for token, for drafts that are right, wrong, partly right, and random.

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

## Limitations

- One request at a time, greedy decoding only, and a prompt written for Python files.
- All numbers come from one 1.5B model on one laptop. Larger models and batched serving were not measured.
- The pointer's settings were chosen while looking at CanItEdit, and no held-out set was evaluated.
- A file that contains a triple backtick cannot be edited, because the closing code fence ends the output.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| The first start seems to hang | The model is being downloaded. Setting the `HF_TOKEN` environment variable speeds up downloads from the Hugging Face Hub. |
| The page reports "output differs" | Rounding in 16-bit numbers at a near-tie. Start with `--dtype float32` for exact agreement; it is slower overall. |
| The first edit of a file is slower than the next ones | The backend compiles each new input shape once. Run an edit once before timing it. |
| The machine runs out of memory | Use the smaller model: `--model Qwen/Qwen2.5-Coder-0.5B-Instruct`. |
| "Address already in use" | Another process holds the port. Choose a different one with `--port 7861`. |

## Background and credits

- Speculative decoding: Y. Leviathan, M. Kalman, and Y. Matias, "Fast Inference from Transformers via Speculative Decoding," ICML 2023.
- Prompt lookup decoding, the idea of copying the draft from the input: A. Saxena, https://github.com/apoorvumang/prompt-lookup-decoding
- EfficientEdit, the closest research on code editing: P. Wang et al., ASE 2025, arXiv:2506.02780. It trains a draft model and relaxes the check; PatchSprint trains nothing and keeps the output unchanged.
- Benchmark: F. Cassano et al., "Can It Edit? Evaluating the Ability of Large Language Models to Follow Code Editing Instructions," arXiv:2312.12450, MIT license. https://huggingface.co/datasets/nuprl/CanItEdit
- Model: B. Hui et al., "Qwen2.5-Coder Technical Report," arXiv:2409.12186.

Model weights and the benchmark are downloaded at run time and are not part of this repository.

## License

MIT. See [LICENSE](LICENSE).
