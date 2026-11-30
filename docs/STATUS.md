# Current Status

Last updated: 2026-11-29 (America/Los_Angeles).

Scope follows `DECISIONS.md` D006: the minimal course deliverable due 2026-12-06 (a recorded presentation and a report).

## Implemented and Verified

| Item | Evidence |
| --- | --- |
| Greedy speculative decoding loop (`patchsprint/engine.py`) | 75 tests on a random-weight Qwen2 model: full, partial, and zero acceptance, random drafts, stop tokens, length limits, cache-length invariant. Six injected bugs were each caught. |
| Shared proposers (`patchsprint/proposers.py`) | Replay outputs are byte-identical before and after the move. Replaying each proposer on the model's own output reproduces the engine's step counts in 630/630 benchmark runs (E004). |
| Standard decoding baseline | Token-identical to `transformers` `generate` (repetition penalty off) on 105/105 problems at the same speed (E004). |
| Benchmark (`patchsprint/bench.py`) | Harness validated in E002. Full run E004 and float32 control E005 finished without failures or truncated outputs. |
| Gradio application (`patchsprint/app.py`) | Driven end to end in Chrome with the 1.5B model. Eight screenshots of real states in `patchsprint/results/demo/`, taken by `scripts/capture_screenshots.py`. |
| Installation commands in `README.md` | Run in a fresh environment: install succeeds and 82 tests pass. |
| Report (`report/`) | `report/build.sh` generates every number from the result files and fails if the main text exceeds 8 pages or a number is unresolved. Current build: 17 pages, main text 8. An independent review recomputed every number in the report from the result files and found no mismatch; its wording and presentation findings were applied on 2026-11-29. |
| Slides (`presentation/`) | `build_slides.js` fails if a slide has more than three objects. Current build: 10 slides, structure validated, every slide rendered and inspected. |

## Results (E004 to E006)

Qwen2.5-Coder-1.5B-Instruct on an Apple M1 Pro, all 105 CanItEdit problems.

- Speed, float16: `hybrid_k16` is 2.91x faster end to end than standard greedy decoding, `pointer_k16` 3.01x, `hybrid_k32` 3.31x, the prompt lookup built into `transformers` 1.92x. No problem became slower.
- Equivalence: `hybrid_k16` is token-identical to standard decoding on 103/105 problems in float16 and on 105/105 in float32. The differing positions are near-ties (float32 logit gaps of 0.001 to 0.024), and float32 standard decoding sides with the differing outputs.
- Functional correctness: 31/105 edits pass the hidden tests with every method, and the passing set is the same for all. In 8 problems the model returned the file unchanged.
- Cost of verification: a decoding pass with drafts takes about twice as long as a one-token pass (55 ms against 28 ms).

## Findings

- `generate` with `do_sample=False` is not plain greedy for Qwen2.5-Coder: the default generation config applies a repetition penalty (D007).
- bfloat16 logits on MPS are too coarse to preserve greedy choices; float16 is close, float32 exact in practice (D009).
- A proposer with a higher acceptance rate can be faster than one that commits more tokens per pass, because rejected drafts still pay for a pass (E004).

## Not Implemented

Cut by D006: vLLM integration, CUDA/Triton kernels, GPU profiling, 7B/14B/32B models, HPC runs, the concurrency study, adaptive draft length, the diff-format baseline, extra tasks beyond CanItEdit, cancellation, the request lifecycle, and the VS Code extension.

## Resource and Environment Facts

- Development and all measurements: Apple M1 Pro, 16 GB, macOS 27.2.1, MPS backend.
- Python 3.12.14, torch 2.15.0, transformers 5.24.1, gradio 6.32.0; versions pinned in `patchsprint/requirements.txt`.
- Model snapshot: `Qwen/Qwen2.5-Coder-1.5B-Instruct` at `2e1fd397ee46e1388853d2af2c993145b0f1098a`.
- NEU HPC access was set up on 2026-10-24 but is unused for any result here.
- Building the report needs a LaTeX installation; building the slides needs Node.js and `npm install` in `presentation/`.

## Open Points for the User

1. The repository is private. The report links to it as public, so it must be made public (or the code submitted as a zip) before the deadline.
2. The AI-prompt record covers the Claude Code sessions only. Prompts from any other AI tool must be added by hand (`AI_USAGE.md`).
3. A code license has not been chosen.
4. The presentation video still has to be recorded.

## Maintenance History

| Date | Change | Verification and limitations |
| --- | --- | --- |
| 2026-10-16 | Created 28 scaffold files and the design baseline; initialized main | Initial local links, code fences, context-copy consistency, and representative ignore rules passed; no model or functional tests, commits, or remotes |
| 2026-10-16 | Translated repository documentation and recorded the English-only policy | All 27 non-exempt files contain ASCII-only English text; filenames, local links, and fences checked; PROJECT_CONTEXT.md SHA-256 unchanged |
| 2026-10-24 | Added the trace-replay study and the proposal | 7 replay tests pass; results in `patchsprint/results/upper_bound/` |
| 2026-11-27 | Reduced the scope (D006); implemented the engine, benchmark, and application; removed placeholder directories for cut modules | 82 tests pass; harness validated; application verified in a browser |
| 2026-11-27 | Ran E004 to E006; wrote the report and built the slides | Results as above; report and slides built from the result files |
| 2026-11-29 | Added a button that loads the edited file as the next original, for multi-round editing | Browser test of the flow and its three guards passes; 82 tests pass |
| 2026-11-29 | Revised the report after an independent review; reworked the application layout (controls and instruction above the file, input problems shown in the result panel); retook the screenshots; rebuilt the slides | 82 tests pass; application driven in Chrome; report builds within the page limit; slides validated and rendered |
