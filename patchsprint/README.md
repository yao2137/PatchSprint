# PatchSprint Code

Setup, the demo, tests, and the benchmark are described in the [repository README](../README.md). This file documents the trace-replay study that was done for the proposal, before any model was run.

## Trace Replay: How Much of an Edited File Is Copied?

`analysis/copy_upper_bound.py` replays greedy speculative decoding on CanItEdit without a model. It treats each reference solution as the model output and counts forward passes for several proposers.

Assumptions: (1) teacher forcing, meaning the model is assumed to emit exactly the reference solution; (2) speedup is counted in forward passes, which equals wall-clock speedup only if verifying a draft costs the same as decoding one token.

```bash
bash scripts/download_data.sh
.venv/bin/python analysis/copy_upper_bound.py \
  --data data/raw/canitedit/test-00000-of-00001.parquet \
  --tokenizer data/raw/qwen2.5-coder-tokenizer/tokenizer.json \
  --out results/upper_bound
.venv/bin/python analysis/plot_upper_bound.py --results results/upper_bound
```

Outputs: `results/upper_bound/per_problem.csv`, `summary.json`, `fig_copy_fraction.png`, and `fig_speedup_vs_cost.png`.

| Proposer | Description |
| --- | --- |
| `ctx_oracle` | Drafts the longest true continuation found anywhere in input + output. Upper bound for copy-based proposers. |
| `align_oracle` | Follows only the monotonic diff alignment. Not an upper bound, because it misses non-monotonic reuse. |
| `ngram` | Stateless prompt lookup: longest suffix match (n = 2 to 5), earliest position wins. |
| `pointer` | Alignment pointer (COPY / EDIT / RESYNC) into the source only. |
| `hybrid` | Pointer with n-gram fallback over input + output while resync fails. |

The two oracles need the reference solution and exist only in the replay. The other three live in `proposers.py` and are the same classes the real decoding loop uses, so the replay and the engine cannot drift apart.

The pointer parameters were chosen while looking at CanItEdit, so the numbers are not a held-out estimate.
