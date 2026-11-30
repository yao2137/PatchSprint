"""Write numbers.tex and the result tables of the report from the benchmark files.

The report never contains a hand-typed measurement: every number is a macro
defined here. Run from the report directory:

    ../patchsprint/.venv/bin/python make_numbers.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

LABELS = {
    "plain": "Standard greedy (this engine)",
    "hf_greedy": "Transformers \\texttt{generate}, greedy",
    "hf_pld": "Transformers prompt lookup",
    "ngram": "N-gram lookup",
    "pointer": "Pointer",
    "hybrid": "Hybrid (pointer + n-gram)",
}


def macro(name: str, value) -> str:
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def res(config: str, key: str, value) -> str:
    """One entry of the \\res{config}{key} lookup table."""
    return f"\\expandafter\\def\\csname res@{config}@{key}\\endcsname{{{value}}}"


def per_pass_seconds(g: pd.DataFrame) -> float:
    """Mean time of a decoding pass after the prefill pass."""
    return float((g.seconds - g.prefill_seconds).sum() / (g.forward_passes - 1).sum())


def main() -> None:
    root = Path(__file__).resolve().parent
    results = root.parent / "patchsprint" / "results"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", type=Path, default=results / "bench_1.5b_float16")
    ap.add_argument("--control", type=Path, default=results / "bench_1.5b_float32")
    ap.add_argument("--upper", type=Path, default=results / "upper_bound")
    ap.add_argument("--harness", type=Path, default=results / "harness")
    ap.add_argument("--k", type=int, default=16, help="draft budget quoted in the text")
    args = ap.parse_args()

    summary = json.loads((args.main / "summary.json").read_text())
    runs = pd.read_csv(args.main / "runs.csv")
    upper = pd.read_csv(args.upper / "per_problem.csv")
    replay = json.loads((args.upper / "summary.json").read_text())
    harness = json.loads((args.harness / "harness_validation.json").read_text())
    n = summary["n_problems"]
    configs = [c for c in summary if c != "n_problems"]
    has_tests = "tests_pass" in runs
    lines = ["% Written by make_numbers.py from the benchmark result files. Do not edit.",
             "\\makeatletter", "\\newcommand{\\res}[2]{\\csname res@#1@#2\\endcsname}", "\\makeatother"]

    # -- per-configuration lookup table --------------------------------------
    for c in configs:
        s = summary[c]
        g = runs[runs.config == c]
        entries = {
            "tps": f"{s['tokens_per_second']:.1f}",
            "speedup": f"{s['speedup_total']:.2f}",
            "speedupOne": f"{s['speedup_total']:.1f}",
            "median": f"{s['speedup_median']:.2f}",
            "exact": f"{int(g.exact_match.sum())}",
            "complete": f"{int(g.complete.sum())}",
            "tests": f"{int(g.tests_pass.sum())}" if has_tests else "n/a",
        }
        if "tokens_per_forward_pass" in s:
            entries["perpass"] = f"{s['tokens_per_forward_pass']:.2f}"
            entries["perpassOne"] = f"{s['tokens_per_forward_pass']:.1f}"
            entries["accept"] = f"{100 * s['acceptance_rate']:.0f}" if s.get("acceptance_rate") is not None else "n/a"
            entries["passms"] = f"{1000 * per_pass_seconds(g):.0f}"
        lines += [res(c, k, v) for k, v in entries.items()]

    # -- headline numbers -------------------------------------------------------
    plain, hyb = runs[runs.config == "plain"].set_index("problem_id"), runs[runs.config == f"hybrid_k{args.k}"].set_index("problem_id")
    speed = (plain.seconds / hyb.seconds).dropna()
    copied = hyb.accepted / hyb.output_tokens
    # Cost of a decoding pass relative to standard decoding, for every configuration of this engine that drafts.
    base_pass = per_pass_seconds(runs[runs.config == "plain"])
    own = [c for c in configs if c.split("_k")[0] in ("ngram", "pointer", "hybrid")]
    pass_ratios = [per_pass_seconds(runs[runs.config == c]) / base_pass for c in own]
    long_draft_ms = [1000 * per_pass_seconds(runs[runs.config == c]) for c in own if c.startswith("hybrid") and int(c.split("_k")[1]) >= 8]
    lines += [
        macro("nProblems", n),
        macro("copyMedian", f"{100 * upper.copy_frac_m8.median():.0f}"),
        macro("harnessRefPass", harness["reference_passes"]),
        macro("harnessOrigFail", harness["original_fails"]),
        macro("plainTps", f"{summary['plain']['tokens_per_second']:.0f}"),
        macro("plainSecSixHundred", f"{600 / summary['plain']['tokens_per_second']:.0f}"),
        macro("hybridSpeedup", f"{summary[f'hybrid_k{args.k}']['speedup_total']:.1f}"),
        macro("hybridPassReduction", f"{summary[f'hybrid_k{args.k}']['tokens_per_forward_pass']:.1f}"),
        macro("outputTokens", f"{int(plain.output_tokens.sum()):,}".replace(",", "{,}")),
        macro("meanOutputTokens", f"{plain.output_tokens.mean():.0f}"),
        macro("hybridSpeedMin", f"{speed.min():.2f}"),
        macro("hybridSpeedMax", f"{speed.max():.2f}"),
        macro("hybridSlower", int((speed < 1).sum())),
        macro("hybridAtLeastTwo", int((speed >= 2).sum())),
        macro("hybridCopiedShare", f"{100 * hyb.accepted.sum() / hyb.output_tokens.sum():.0f}"),
        macro("hybridCopyCorr", f"{speed.corr(copied.loc[speed.index], method='spearman'):.2f}"),
        macro("passCostRatio", f"{per_pass_seconds(hyb) / per_pass_seconds(plain):.2f}"),
        macro("passRatioMin", f"{min(pass_ratios):.1f}"),
        macro("passRatioMax", f"{max(pass_ratios):.1f}"),
        macro("passMsMin", f"{min(long_draft_ms):.0f}"),
        macro("passMsMax", f"{max(long_draft_ms):.0f}"),
        macro("replayHybridPerPass", f"{replay[f'hybrid_k{args.k}']['aggregate_step_speedup']:.2f}"),
        macro("truncated", int((~plain.complete).sum())),
    ]

    # -- main table ----------------------------------------------------------------
    order = sorted(configs, key=lambda c: summary[c]["speedup_total"])
    rows = []
    for c in order:
        method, _, k = c.partition("_k")
        r = lambda key: f"\\res{{{c}}}{{{key}}}"  # noqa: E731
        drafts = "tokens_per_forward_pass" in summary[c]
        rows.append(
            f"{LABELS[method]} & {k or '--'} & {r('tps')} & {r('speedup')} & {r('median')} & "
            f"{r('perpass') if drafts else '--'} & {r('accept') + chr(92) + '%' if drafts and k else '--'} & "
            f"{r('exact')} & {r('tests')} \\\\"
        )
    (root / "tables").mkdir(exist_ok=True)
    (root / "tables" / "main.tex").write_text("\n".join(rows) + "\n")

    # -- by kind of change ---------------------------------------------------------
    kinds = []
    for kind, g in hyb.groupby("change_kind"):
        base = plain.loc[g.index]
        tests = f"{int(g.tests_pass.sum())}/{len(g)}" if has_tests else "n/a"
        kinds.append(
            f"{kind.capitalize()} & {len(g)} & {base.output_tokens.mean():.0f} & "
            f"{100 * g.accepted.sum() / g.output_tokens.sum():.0f}\\% & {base.seconds.sum() / g.seconds.sum():.2f} & "
            f"{(base.seconds / g.seconds).median():.2f} & {tests} \\\\"
        )
    (root / "tables" / "kinds.tex").write_text("\n".join(kinds) + "\n")
    for kind, g in hyb.groupby("change_kind"):
        lines.append(macro(f"kind{kind.capitalize()}", f"{plain.loc[g.index].seconds.sum() / g.seconds.sum():.2f}"))

    # -- token equivalence across all draft configurations -----------------------------
    drafted = runs[~runs.config.isin(["plain", "hf_greedy"])]
    exact = drafted.groupby("config").exact_match.sum()
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
    divergent = int(drafted[~drafted.exact_match].problem_id.nunique())
    lines += [
        macro("exactMin", int(exact.min())),
        macro("exactMax", int(exact.max())),
        macro("divergentProblems", words.get(divergent, str(divergent))),
        macro("sameTests", "yes" if all(
            (runs[runs.config == c].set_index("problem_id").tests_pass == plain.tests_pass).all() for c in configs) else "no")
        if has_tests else macro("sameTests", "??"),
    ]

    # -- positions where float16 outputs differ (analysis/near_ties.py) ------------------------
    ties = args.main / "near_ties.json"
    (root / "tables").mkdir(exist_ok=True)
    if ties.exists():
        cases = json.loads(ties.read_text())["cases"]
        gaps = [abs(c["float32_plain_minus_other"]) for c in cases]
        lines += [macro("nearTieMax", f"{max(gaps):.3f}"), macro("nearTieMin", f"{min(gaps):.3f}")]
        # The text states that float32 standard decoding picks the other token at every listed position.
        assert all(c.get("float32_plain_choice") == "the other token" for c in cases), "revise the text on near-ties"
        assert json.loads(ties.read_text())["plain_outputs_differing_from_float32"] == len(cases), "revise the text on near-ties"
        tex = lambda t: "\\texttt{" + repr(t)[1:-1].replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("{", "\\{").replace("}", "\\}").replace("#", "\\#").replace("%", "\\%").replace("&", "\\&").replace("$", "\\$").replace("^", "\\^{}").replace("~", "\\~{}") + "}"  # noqa: E731
        rows_ = [f"\\texttt{{{c['name'].replace('_', chr(92) + '_')}}} & {c['position']} & {tex(c['plain_text'])} & {tex(c['other_text'])} & "
                 f"{abs(c['float32_plain_minus_other']):.3f} & {len(c['configs'])} \\\\" for c in cases]
        (root / "tables" / "near_ties.tex").write_text("\n".join(rows_) + "\n")
    else:
        lines += [macro("nearTieMax", "??"), macro("nearTieMin", "??")]
        (root / "tables" / "near_ties.tex").write_text("pending & & & & & \\\\\n")

    # -- how close the outputs stay to the original file (analysis/check_replay.py) ---------
    align = args.main / "alignment.json"
    if align.exists():
        a = json.loads(align.read_text())
        lines += [macro("noEdit", a["unchanged_outputs"]), macro("modelAligned", f"{a['model_aligned_pct']:.1f}"),
                  macro("refAligned", f"{a['reference_aligned_pct']:.1f}")]
    else:
        lines += [macro(name, "??") for name in ("noEdit", "modelAligned", "refAligned")]

    # -- replay cross-check (analysis/check_replay.py writes this file) ------------------
    check = args.main / "replay_check.json"
    if check.exists():
        c = json.loads(check.read_text())
        lines += [macro("replayRows", c["checked"]), macro("replayMismatches", c["mismatches"])]
    else:
        lines += [macro("replayRows", "??"), macro("replayMismatches", "??")]

    # -- float32 control -------------------------------------------------------------
    if (args.control / "summary.json").exists():
        cs = json.loads((args.control / "summary.json").read_text())
        cr = pd.read_csv(args.control / "runs.csv")
        ch = cr[cr.config == f"hybrid_k{args.k}"]
        lines += [
            macro("controlExact", int(ch.exact_match.sum())),
            macro("controlN", cs["n_problems"]),
            macro("controlSpeedup", f"{cs[f'hybrid_k{args.k}']['speedup_total']:.2f}"),
            macro("controlPlainTps", f"{cs['plain']['tokens_per_second']:.1f}"),
            macro("controlTests", int(ch.tests_pass.sum()) if "tests_pass" in ch else "n/a"),
        ]
    else:
        lines += [macro(name, "??") for name in ("controlExact", "controlN", "controlSpeedup", "controlPlainTps", "controlTests")]

    (root / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"numbers.tex: {len(lines)} lines; tables/main.tex: {len(rows)} rows; n = {n}")


if __name__ == "__main__":
    main()
