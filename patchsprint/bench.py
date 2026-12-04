"""Benchmark decoding methods on CanItEdit: speed, token equivalence, test pass rate.

Phase 1 (timed) generates every (problem, configuration) pair on one device, one
request at a time, in a per-problem random order. Each pair runs `--repeats` times
back to back and the fastest run is reported, because the first run of a new
tensor shape can include one-off backend compilation. Phase 2 (untimed) runs each
problem's hidden tests on the generated files. Rows are appended to runs.jsonl as
they finish, so an interrupted run resumes where it stopped.

A configuration is a method plus a draft budget k, named like `hybrid_k16`.
`plain` and `hf_greedy` take no draft. Running again with more configurations
extends the same output directory.

Methods:
    plain      ordinary greedy decoding in the PatchSprint loop (k = 0); the reference output
    ngram      stateless n-gram lookup over source + output
    pointer    alignment pointer into the source file
    hybrid     pointer with n-gram fallback
    hf_greedy  transformers `generate`, greedy (independent baseline for the loop itself)
    hf_pld     transformers `generate` with prompt lookup decoding
Both transformers baselines run with repetition_penalty=1.0: the model's default
generation config applies a penalty even when sampling is off, which is not greedy.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import torch
import transformers
from transformers import StoppingCriteria

from engine import DEFAULT_MODEL, Editor

OURS = ("plain", "ngram", "pointer", "hybrid")
HF = ("hf_greedy", "hf_pld")
WARMUP_CODE = "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n"
WARMUP_INSTRUCTION = "Add a function mul that multiplies two numbers."


# ---------------------------------------------------------------------------
# Functional tests
# ---------------------------------------------------------------------------


def run_tests(code: str, tests: str, timeout: float = 120) -> bool:
    """CanItEdit protocol: the edited file followed by the test code must exit with 0."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.py"
        path.write_text(code + "\n\n" + tests)
        try:
            proc = subprocess.run([sys.executable, "-I", str(path)], cwd=tmp, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False
        return proc.returncode == 0


def run_tests_many(jobs: list[tuple[str, str]], workers: int = 4) -> list[bool]:
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda job: run_tests(*job), jobs))


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


class _Stop(StoppingCriteria):
    """Applies the PatchSprint stop rule inside transformers `generate`."""

    def __init__(self, editor: Editor, prompt_len: int):
        self.is_stop, self.seen, self.done = editor.stopper(), prompt_len, False

    def __call__(self, input_ids, scores, **kwargs):
        for token in input_ids[0, self.seen :].tolist():
            self.done = self.done or self.is_stop(token)
        self.seen = input_ids.shape[1]
        return torch.full((input_ids.shape[0],), self.done, device=input_ids.device, dtype=torch.bool)


def generate_hf(editor: Editor, code: str, instruction: str, method: str, k: int, max_new_tokens: int) -> dict:
    prompt = editor.prompt_ids(code, instruction)
    ids = torch.tensor([prompt], device=editor.model.device)
    extra = {"prompt_lookup_num_tokens": k} if method == "hf_pld" else {}
    start = time.perf_counter()
    out = editor.model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        do_sample=False,
        repetition_penalty=1.0,  # the model's default config sets a penalty, which is not plain greedy
        max_new_tokens=max_new_tokens,
        stopping_criteria=[_Stop(editor, len(prompt))],
        pad_token_id=editor.tokenizer.pad_token_id,
        **extra,
    )
    tokens = out[0, len(prompt) :].tolist()
    seconds = time.perf_counter() - start
    # Assisted generation can run a few tokens past the stop; cut at the same rule as our loop.
    is_stop, complete = editor.stopper(), False
    for j, token in enumerate(tokens):
        if is_stop(token):
            tokens, complete = tokens[: j + 1], True
            break
    return {
        "tokens": tokens, "code": editor.extract_code(tokens), "prompt_tokens": len(prompt),
        "seconds": seconds, "prefill_seconds": None, "forward_passes": None,
        "drafted": None, "accepted": None, "complete": complete,
    }  # fmt: skip


def generate(editor: Editor, code: str, instruction: str, method: str, k: int) -> dict:
    max_new_tokens = editor.default_max_new_tokens(code)
    if method in HF:
        return generate_hf(editor, code, instruction, method, k, max_new_tokens)
    r = editor.edit(code, instruction, method=method, k=k, max_new_tokens=max_new_tokens)
    return {
        "tokens": r.tokens, "code": r.code, "prompt_tokens": r.prompt_tokens,
        "seconds": r.seconds, "prefill_seconds": r.prefill_seconds, "forward_passes": r.forward_passes,
        "drafted": r.drafted, "accepted": r.accepted, "complete": r.complete,
    }  # fmt: skip


def model_commit(model_id: str) -> str | None:
    """Revision of the locally cached model snapshot (the name of its snapshot directory)."""
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(model_id, "config.json")
        return Path(path).parent.name if isinstance(path, str) else None
    except Exception:  # the revision is metadata; a lookup failure must not stop a benchmark
        return None


def first_divergence(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def summarize(df: pd.DataFrame) -> dict:
    ref = df[df.config == "plain"].set_index("problem_id")
    summary: dict = {"n_problems": int(df.problem_id.nunique())}
    for config, g in df.groupby("config", sort=False):
        g = g.set_index("problem_id")
        base = ref.loc[g.index]
        s = {
            "n": len(g),
            "output_tokens": int(g.output_tokens.sum()),
            "seconds": float(g.seconds.sum()),
            "tokens_per_second": float(g.output_tokens.sum() / g.seconds.sum()),
            # End-to-end: total reference time / total method time on the same problems.
            "speedup_total": float(base.seconds.sum() / g.seconds.sum()),
            "speedup_median": float((base.seconds / g.seconds).median()),
            "complete_rate": float(g.complete.mean()),
            "exact_match_rate": float(g.exact_match.mean()),
            "deterministic_rate": float(g.deterministic.mean()),
        }
        if g.forward_passes.notna().all():
            s["tokens_per_forward_pass"] = float(g.output_tokens.sum() / g.forward_passes.sum())
            s["acceptance_rate"] = float(g.accepted.sum() / g.drafted.sum()) if g.drafted.sum() else None
            s["verified_tokens_per_output_token"] = float((g.forward_passes.sum() + g.drafted.sum()) / g.output_tokens.sum())
            decode = g.seconds - g.prefill_seconds
            s["speedup_decode_only"] = float((base.seconds - base.prefill_seconds).sum() / decode.sum())
        if "tests_pass" in g and g.tests_pass.notna().all():
            s["test_pass_rate"] = float(g.tests_pass.mean())
        summary[config] = s
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/raw/canitedit/test-00000-of-00001.parquet"))
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--configs", nargs="+",
                    default=["plain", "hf_greedy", "hf_pld_k16", "ngram_k16", "pointer_k16", "hybrid_k16"],
                    help="method, or method_kN for a draft budget of N tokens per forward pass")
    ap.add_argument("--repeats", type=int, default=2, help="runs per configuration; the fastest is reported")
    ap.add_argument("--instruction", default="descriptive", choices=["descriptive", "lazy"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems")
    ap.add_argument("--seed", type=int, default=0, help="seed for the per-problem method order")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--validate-harness", action="store_true",
                    help="only check that reference solutions pass and original files fail, then exit")
    args = ap.parse_args()

    data = pd.read_parquet(args.data).sort_values("id")
    if args.limit:
        data = data.head(args.limit)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.validate_harness:
        after = run_tests_many([(r.after, r.tests) for r in data.itertuples()])
        before = run_tests_many([(r.before, r.tests) for r in data.itertuples()])
        report = {
            "n_problems": len(data),
            "reference_passes": int(sum(after)),
            "original_fails": int(len(before) - sum(before)),
            "reference_failing": [r.full_name for r, ok in zip(data.itertuples(), after) if not ok],
            "original_passing": [r.full_name for r, ok in zip(data.itertuples(), before) if ok],
        }
        (args.out / "harness_validation.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return

    no_draft = ("plain", "hf_greedy")
    configs = []
    for name in args.configs:
        method, _, k = name.partition("_k")
        if method not in OURS + HF or (method in no_draft) != (k == "") or (k and not k.isdigit()):
            ap.error(f"bad configuration {name!r}: use plain, hf_greedy, or one of "
                     "hf_pld, ngram, pointer, hybrid followed by _kN")
        configs.append((method, int(k or 0)))
    if ("plain", 0) not in configs:
        ap.error("--configs must include plain: it is the reference output")

    def name(method: str, k: int) -> str:
        return method if method in no_draft else f"{method}_k{k}"

    runs_path = args.out / "runs.jsonl"
    rows = [json.loads(line) for line in runs_path.read_text().splitlines()] if runs_path.exists() else []
    done = {(r["problem_id"], r["config"]) for r in rows}

    editor = Editor(args.model, device=args.device, dtype=getattr(torch, args.dtype) if args.dtype else None)
    meta = {
        "model": args.model,
        "model_commit": model_commit(args.model),
        "device": editor.device,
        "dtype": str(editor.dtype),
        "configs": [name(m, k) for m, k in configs],
        "repeats": args.repeats,
        "instruction": args.instruction,
        "seed": args.seed,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))

    for method, k in configs:  # warm up every code path once; not recorded
        generate(editor, WARMUP_CODE, WARMUP_INSTRUCTION, method, k)

    rng = random.Random(args.seed)
    with runs_path.open("a") as f:
        for n, row in enumerate(data.itertuples(), 1):
            order = list(configs)
            rng.shuffle(order)
            instruction = getattr(row, f"instruction_{args.instruction}")
            for method, k in order:
                if (row.id, name(method, k)) in done:
                    continue
                runs = [generate(editor, row.before, instruction, method, k) for _ in range(args.repeats)]
                g = min(runs, key=lambda r: r["seconds"])
                rec = {
                    "problem_id": int(row.id), "name": row.full_name, "change_kind": row.taxonomy["change_kind"],
                    "config": name(method, k), "method": method, "k": k,
                    "source_tokens": len(editor.source_ids(row.before)), "output_tokens": len(g["tokens"]), **g,
                    "seconds_runs": [r["seconds"] for r in runs],
                    "deterministic": all(r["tokens"] == g["tokens"] for r in runs),
                }  # fmt: skip
                rows.append(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{n}/{len(data)}] {row.full_name:32s} {rec['config']:12s} {rec['output_tokens']:5d} tok "
                      f"{rec['seconds']:7.2f}s  {rec['output_tokens'] / rec['seconds']:6.1f} tok/s", flush=True)

    df = pd.DataFrame(rows)
    df = df[df.problem_id.isin(data.id)].copy()  # every configuration recorded so far
    ref_tokens = df[df.config == "plain"].set_index("problem_id").tokens
    df["first_divergence"] = [first_divergence(t, ref_tokens[p]) for t, p in zip(df.tokens, df.problem_id)]
    df["exact_match"] = df.first_divergence.isna()

    if not args.skip_tests:
        tests = data.set_index("id").tests
        unique = sorted({(p, c) for p, c, ok in zip(df.problem_id, df.code, df.complete) if ok})
        passed = dict(zip(unique, run_tests_many([(c, tests[p]) for p, c in unique])))
        # A truncated output is a failed edit, whatever its text is.
        df["tests_pass"] = [passed.get((p, c), False) for p, c in zip(df.problem_id, df.code)]

    df.drop(columns=["tokens", "code"]).to_csv(args.out / "runs.csv", index=False)
    summary = summarize(df)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
