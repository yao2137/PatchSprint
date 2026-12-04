# PatchSprint

PatchSprint makes a language model edit code faster without changing what it writes.

When a model edits a file, it usually rewrites the whole file one token at a time, although most of the output is copied from the input. PatchSprint copies the next tokens from the original file as a draft and lets the model check the whole draft in one run. Draft tokens that match the model's own choice are kept, and at the first mismatch the model's own token is used. Every token in the result is still the model's choice, so only the speed changes.

The code is in `patchsprint/`:

| File | Contents |
| --- | --- |
| `engine.py` | The decoding loop: draft, check in one run, keep the matching tokens |
| `proposers.py` | The draft sources, which follow the position of the edit in the original file |
| `app.py` | A web page that edits a Python file and compares the speed with standard decoding |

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

## Results

Measured on the 105 problems of the [CanItEdit](https://huggingface.co/datasets/nuprl/CanItEdit) benchmark with Qwen2.5-Coder-1.5B-Instruct on an Apple M1 Pro laptop.

| Method | Speedup | Output identical to standard decoding | Hidden tests passed |
| --- | ---: | ---: | ---: |
| Standard decoding | 1.00x | reference | 31 of 105 |
| Prompt lookup built into Transformers | 1.92x | 101 of 105 | 31 of 105 |
| PatchSprint, drafts of 16 tokens (default) | 2.91x | 103 of 105 | 31 of 105 |
| PatchSprint, drafts of 32 tokens | 3.31x | 104 of 105 | 31 of 105 |

- No problem became slower. The speedup per problem ranges from 1.05x to 5.47x and is largest when most of the file is copied.
- The few differing outputs come from rounding in 16-bit numbers. With `--dtype float32` all 105 outputs are identical.
- The same 31 edits pass the hidden tests with every method. That rate reflects the small model.
