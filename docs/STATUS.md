# Current Status

Last updated: 2026-11-27 (America/Los_Angeles).

Scope follows `DECISIONS.md` D006: the minimal course deliverable due 2026-12-06 (a recorded presentation and a report).

## Implemented and Verified

| Item | Evidence |
| --- | --- |
| Greedy speculative decoding loop (`patchsprint/engine.py`) | 75 tests on a random-weight Qwen2 model: full, partial, and zero acceptance, random drafts, stop tokens, length limits, cache-length invariant. Six injected bugs were each caught. |
| Shared proposers (`patchsprint/proposers.py`) | Moved out of the replay script without changing behavior: the replay outputs are byte-identical before and after. |
| Standard decoding baseline | Token-identical to `transformers` `generate` with `repetition_penalty=1.0`, at the same speed, on the four problems checked (0.5B, float32). The full comparison is part of E004. |
| Benchmark harness (`patchsprint/bench.py`) | E002: 104 of 105 reference solutions pass their hidden tests and 104 of 105 original files fail them. |
| Gradio demo (`patchsprint/app.py`) | Driven end to end in Chrome with the 0.5B and 1.5B models, light and dark themes, no console errors. Screenshots in `patchsprint/results/demo/`. |
| Trace-replay study from the proposal | E001, `patchsprint/results/upper_bound/`. |

## Findings So Far

- `generate` with `do_sample=False` is not plain greedy for Qwen2.5-Coder: the default generation config applies a repetition penalty (D007).
- On MPS, float32 logits match a CPU float64 reference to within 1e-4 on every code path tested. float16 is off by about 0.02 and bfloat16 by up to 0.19, enough to flip near-ties (E003).
- On the M1 Pro, a verification pass with a draft of up to 16 tokens costs about 1.6 times a one-token pass, so rejected drafts are not free (E003 pilot).

## Running

- E004: full CanItEdit benchmark, Qwen2.5-Coder-1.5B-Instruct, float16, nine configurations, two repeats. Started 2026-11-27 14:54.
- E005: float32 control with `plain` and `hybrid_k16`, queued behind E004.

No result from E004 or E005 is reported until the run has finished.

## Not Implemented

Cut by D006: vLLM integration, CUDA/Triton kernels, GPU profiling, 7B/14B/32B models, HPC runs, the concurrency study, adaptive draft length, the diff-format baseline, extra tasks beyond CanItEdit, cancellation, and the request lifecycle.

Optional and not started: a thin VS Code extension.

## Resource and Environment Facts

- Development and all measurements: Apple M1 Pro, 16 GB, macOS 27.2.1, MPS backend.
- Python 3.12.14, torch 2.15.0, transformers 5.24.1, gradio 6.32.0; versions pinned in `patchsprint/requirements.txt`.
- Model snapshot: `Qwen/Qwen2.5-Coder-1.5B-Instruct` at `2e1fd397ee46e1388853d2af2c993145b0f1098a`.
- NEU HPC access remains unverified and unused.

## Next Steps

1. Finish E004 and E005; generate figures; add the result tables to `README.md` and `EXPERIMENTS.md`.
2. Verify the README installation commands in a fresh environment.
3. Export the AI prompt records required by the course (`AI_USAGE.md`).
4. Write the report and the presentation; record the demo.
5. Choose a license and publish the repository. Both need a user decision.

## Maintenance History

| Date | Change | Verification and limitations |
| --- | --- | --- |
| 2026-10-16 | Created 28 scaffold files and the design baseline; initialized main | Initial local links, code fences, context-copy consistency, and representative ignore rules passed; no model or functional tests, commits, or remotes |
| 2026-10-16 | Translated repository documentation and recorded the English-only policy | All 27 non-exempt files contain ASCII-only English text; filenames, local links, and fences checked; PROJECT_CONTEXT.md SHA-256 unchanged |
| 2026-10-24 | Added the trace-replay study and the proposal | 7 replay tests pass; results in `patchsprint/results/upper_bound/` |
| 2026-11-27 | Reduced the scope (D006); implemented the engine, benchmark, and demo; removed placeholder directories for cut modules | 82 tests pass; harness validated; demo verified in a browser; full benchmark still running at the time of this update |
