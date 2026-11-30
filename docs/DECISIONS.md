# Decision Log

Record the date, status, evidence, and reconsideration conditions for each decision. Keep proposals separate from user-confirmed goals.

## D001: Project Direction

- Date: 2026-10-16.
- Status: confirmed by the user.
- Decision: build a PatchSprint backend and a lightweight VS Code editing extension, focused on code editing and AI Infra inference.
- Evidence: the user explicitly selected this project and requested technical depth, practical value, and an effective interview demonstration.
- Constraints: solo development; quality first; learn PyTorch and CUDA through implementation without lowering the final standard because of current experience.

## D002: Separate Context, Guidance, and Progress

- Date: 2026-10-16.
- Status: organization authorized by the user.
- Decision: keep full background in `PROJECT_CONTEXT.md`, concise working guidance in root `AGENTS.md`, and actual progress in `STATUS.md`.
- Rationale: avoid mixing long-term goals with changing implementation status or loading the full context for every task.
- Maintenance: record important tradeoffs here and experiments in `EXPERIMENTS.md`.

## D003: Initial Implementation Boundary

- Date: 2026-10-16.
- Status: design proposal; not validated through implementation.
- Proposal: Python single-file editing, explicit user requests, full-file output, and greedy decoding. Establish ordinary decoding and verification correctness first.
- Pending: model editing capability, backend versions, resources, output format, and further user direction.
- Evaluation requirement: retain diff generation as an alternative. Product design must not exclude a strong baseline in advance.

## D004: Configurable Model Scale

- Date: 2026-10-16.
- Status: design requirement; specific checkpoints and configurations remain unverified.
- Decision: support existing checkpoints and expand from 7B to 14B/32B or other sizes as resources allow.
- Constraints: changing a parameter-count setting does not turn an existing checkpoint into a larger model. Lock weights for each request and recheck state and quality after a switch.
- Scope: pretraining a foundation model from scratch is not the default project direction.

## D005: English-Only Repository

- Date: 2026-10-16.
- Status: explicitly required by the user.
- Decision: all repository text must be in English, including future documentation, comments, examples, and product messages.
- Sole exception: preserve the existing `docs/PROJECT_CONTEXT.md` background prompt unchanged.
- Maintenance: enforce this rule through `AGENTS.md` and check edited files for untranslated content.

## D006: Minimal Course Deliverable

- Date: 2026-11-27.
- Status: confirmed by the user. Supersedes the scope of D001, D003, and D004 for the course submission due 2026-12-06.
- Decision: ship the smallest version that works end to end and can be demonstrated.
  - Kept: a greedy speculative decoding loop on Hugging Face Transformers, the n-gram, pointer, and hybrid proposers, a CanItEdit benchmark (wall-clock speed, token equivalence, test pass rate), and a Gradio web demo.
  - Cut: vLLM integration, CUDA/Triton kernels and GPU profiling, 14B/32B scaling, the concurrency study, adaptive draft length, the diff-format baseline, extra open-source tasks, cancellation, and the request lifecycle.
  - Optional, only if time remains: a thin VS Code extension and an HPC run with a 7B model.
- Compute: an Apple M1 Pro laptop (16 GB, MPS) with Qwen2.5-Coder-1.5B-Instruct. The code does not depend on the device.
- Evidence: explicit user selections in the 2026-11-27 session.
- Costs and limitations: results describe one small model on one laptop GPU. The proposal's B200, 7B, vLLM, and concurrency plans were not executed and must be reported as such.
- Reconsideration conditions: verified HPC access with time to spare before the deadline.

## D007: Target Decoding Rule

- Date: 2026-11-27.
- Status: accepted; implemented in `patchsprint/engine.py`.
- Decision: the target rule is plain greedy decoding (argmax, no repetition penalty). The chat prompt ends with an opened Python code block, so the first generated token is the first token of the edited file. Decoding stops at an end-of-turn token or at the token that completes a closing code fence. An output that reaches the length limit is incomplete and counts as a failed edit.
- Evidence: `transformers` `generate` with `do_sample=False` still applies the `repetition_penalty` from the model's default generation config. On CanItEdit problem `1_cipher` this changed the output at token 371, where the unpenalized top-1 logit leads by 0.10 on a CPU float64 reference. With `repetition_penalty=1.0`, `generate` and the PatchSprint loop produce identical tokens on the four problems checked (Qwen2.5-Coder-0.5B-Instruct, float32, MPS).
- Costs and limitations: files that contain a triple backtick cannot be edited, because the fence ends the output. No CanItEdit file contains one.

## D008: Timing Protocol

- Date: 2026-11-27.
- Status: accepted; implemented in `patchsprint/bench.py`.
- Decision: one request at a time, a per-problem random order of configurations, a warm-up request per configuration, and two back-to-back runs per (problem, configuration) with the faster one reported. Times are end to end, prefill included.
- Evidence: with Qwen2.5-Coder-0.5B-Instruct in float32 on MPS, three repeats of plain decoding took 9.38, 9.30, and 9.04 s on one problem, while the first speculative run on a new problem was up to 1.7 times slower than later runs (0.90 s, then 0.53 s and 0.52 s). Cold timings therefore understate the speedup; the protocol removes that bias for every method.
- Costs and limitations: the benchmark takes twice as long. Reported latencies describe a warm server, not the first request after start-up.

## D009: Numeric Precision

- Date: 2026-11-27.
- Status: accepted; default in `patchsprint/engine.py` (float16 on a GPU, float32 on CPU).
- Decision: run and report in float16, verify equivalence with a float32 control, and do not use bfloat16.
- Evidence: E003 (bfloat16 logits differ from a float64 reference by up to 0.19 on MPS and can collapse a 0.10 lead into a tie; float16 is off by about 0.02; float32 by less than 0.0001). E004 to E006 (float16: 103/105 identical for `hybrid_k16`; float32: 105/105; the four differing positions have float32 logit gaps of 0.001 to 0.024).
- Costs and limitations: float16 is not exactly reproducible across decoding paths. The application reports a difference when it occurs and offers `--dtype float32`.
- Reconsideration conditions: a device where bfloat16 logits are computed with more precision than they are stored.

## D010: Report and Slide Format

- Date: 2026-11-27.
- Status: confirmed by the user.
- Decision: the report is written in LaTeX with the course's section order, a numbered reference list, and the author line "Yao Huang"; its AI-prompt record is given in English translation. Every measured number in the report is generated from the result files by `report/make_numbers.py`. The slides are a PowerPoint deck with at most three objects per slide and a soft white-and-gray theme, built by `presentation/build_slides.js`, which fails if a slide exceeds three objects.
- Evidence: user selections and messages in the 2026-11-27 session.

## New Decision Template

```text
ID and title:
Date:
Status: proposed / accepted / superseded
Problem:
Options considered:
Decision and rationale:
Evidence (code, experiment, or user instruction):
Costs and limitations:
Reconsideration conditions:
```
