"""Figures for the measured benchmark (reads results of bench.py)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from plot_upper_bound import GRID, SERIES, SURFACE, TEXT, TEXT_2, style_axes  # noqa: E402

NEUTRAL = "#8d8c88"  # reference methods that are not a PatchSprint proposer
# Names as used in the report's text and tables.
NAMES = {
    "plain": "Standard greedy decoding",
    "hf_greedy": "Transformers generate (greedy)",
    "hf_pld": "Transformers prompt lookup",
    "ngram": "N-gram lookup",
    "pointer": "Pointer",
    "hybrid": "Hybrid",
}


def label(config: str) -> tuple[str, str]:
    method = config.split("_k")[0]
    return NAMES[method], SERIES[method][1] if method in SERIES else NEUTRAL


def fig_speedup(summary: dict, k: int, title: str, out: Path) -> None:
    configs = [c for c in summary if c != "n_problems" and (c in ("plain", "hf_greedy") or c.endswith(f"_k{k}"))]
    configs.sort(key=lambda c: summary[c]["speedup_total"])
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(configs) + 1.3), facecolor=SURFACE)
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    values = [summary[c]["speedup_total"] for c in configs]
    ax.barh(range(len(configs)), values, height=0.58, color=[label(c)[1] for c in configs])
    ax.set_yticks(range(len(configs)), [label(c)[0] for c in configs], fontsize=9, color=TEXT)
    for i, c in enumerate(configs):
        s = summary[c]
        ax.text(values[i] + max(values) * 0.012, i, f"{values[i]:.2f}x   {s['tokens_per_second']:.0f} tok/s",
                va="center", fontsize=8.5, color=TEXT)
    ax.set_xlim(0, max(values) * 1.3)
    ax.set_xlabel("End-to-end speedup over standard greedy decoding (prefill included)", fontsize=9, color=TEXT)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_k_sweep(summary: dict, sim: dict | None, ks: list[int], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.55), facecolor=SURFACE)
    panels = [
        ("speedup_total", "End-to-end speedup (x)", "(a) Measured speedup"),
        ("tokens_per_forward_pass", "Output tokens per forward pass",
         "(b) Tokens per pass: measured (solid),\nreplay on reference solutions (dashed)"),
    ]
    for ax, (metric, ylabel, title) in zip(axes, panels):
        style_axes(ax)
        for key, (name, color, marker) in SERIES.items():
            have = [k for k in ks if f"{key}_k{k}" in summary]
            if not have:
                continue
            ys = [summary[f"{key}_k{k}"][metric] for k in have]
            swept = len(have) > 1  # a method measured at one k is drawn as a single marker
            ax.plot(have, ys, color=color, linewidth=2 if swept else 0, marker=marker, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, label=NAMES[key])
            if swept:
                ax.annotate(f"{ys[-1]:.2f}", (have[-1], ys[-1]), xytext=(7, 0), textcoords="offset points",
                            va="center", fontsize=8, color=TEXT)
            if sim and swept and metric == "tokens_per_forward_pass":
                sim_ks = [k for k in ks if f"{key}_k{k}" in sim]
                sim_ys = [sim[f"{key}_k{k}"]["aggregate_step_speedup"] for k in sim_ks]
                ax.plot(sim_ks, sim_ys, color=color, linewidth=1.3, linestyle=(0, (4, 3)))
                ax.annotate(f"{sim_ys[-1]:.2f}", (sim_ks[-1], sim_ys[-1]), xytext=(7, 0),
                            textcoords="offset points", va="center", fontsize=8, color=TEXT)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set_xlabel("Draft budget k", fontsize=9, color=TEXT)
        ax.set_ylabel(ylabel, fontsize=9, color=TEXT)
        ax.set_title(title, fontsize=9, color=TEXT, loc="left")
        ax.set_xlim(ks[0] / 1.15, ks[-1] * 1.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=TEXT,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def write_table(summary: dict, out: Path) -> None:
    """Markdown table of every configuration, slowest first."""
    n = summary["n_problems"]
    configs = sorted((c for c in summary if c != "n_problems"), key=lambda c: summary[c]["speedup_total"])
    lines = [
        "| Configuration | Tokens/s | Speedup, total time | Speedup, median problem | Tokens per forward pass "
        "| Draft acceptance | Token-identical to `plain` | Hidden tests passed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in configs:
        s = summary[c]
        per_pass = f"{s['tokens_per_forward_pass']:.2f}" if "tokens_per_forward_pass" in s else "n/a"
        accept = f"{s['acceptance_rate']:.0%}" if s.get("acceptance_rate") is not None else "n/a"
        tests = f"{round(s['test_pass_rate'] * n)}/{n}" if "test_pass_rate" in s else "not run"
        lines.append(
            f"| `{c}` | {s['tokens_per_second']:.1f} | {s['speedup_total']:.2f}x | {s['speedup_median']:.2f}x "
            f"| {per_pass} | {accept} | {round(s['exact_match_rate'] * n)}/{n} | {tests} |"
        )
    out.write_text("\n".join(lines) + "\n")


def fig_per_problem(runs: pd.DataFrame, config: str, out: Path) -> None:
    ref = runs[runs.config == "plain"].set_index("problem_id")
    g = runs[runs.config == config].set_index("problem_id")
    copied = 100 * g.accepted / g.output_tokens
    speedup = ref.seconds.loc[g.index] / g.seconds
    fig, ax = plt.subplots(figsize=(3.4, 2.55), facecolor=SURFACE)
    style_axes(ax)
    ax.scatter(copied, speedup, s=22, color=SERIES["hybrid"][1], edgecolor=SURFACE, linewidth=0.8, alpha=0.9)
    ax.axhline(1.0, color=TEXT_2, linewidth=1.0)
    ax.text(1, 1.0, "break-even", fontsize=8, color=TEXT_2, va="bottom", ha="left")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, None)
    ax.set_xlabel("Output tokens from accepted drafts (%)", fontsize=9, color=TEXT)
    ax.set_ylabel("End-to-end speedup (x)", fontsize=9, color=TEXT)
    ax.set_title(f"{label(config)[0]}, k = {config.split('_k')[1]}: one point per problem", fontsize=9, color=TEXT, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True, help="directory with runs.csv, summary.json, meta.json")
    ap.add_argument("--sim", type=Path, default=None, help="summary.json of copy_upper_bound.py for the replay overlay")
    ap.add_argument("--k", type=int, default=16, help="draft budget shown in the bar chart and the scatter")
    args = ap.parse_args()
    summary = json.loads((args.results / "summary.json").read_text())
    meta = json.loads((args.results / "meta.json").read_text())
    runs = pd.read_csv(args.results / "runs.csv")
    model = meta["model"].split("/")[-1]
    title = f"CanItEdit, {model}, k = {args.k} (n={summary['n_problems']})"
    write_table(summary, args.results / "summary.md")
    fig_speedup(summary, args.k, title, args.results / "fig_speedup.png")
    fig_per_problem(runs, f"hybrid_k{args.k}", args.results / "fig_per_problem.png")
    ks = sorted(runs.k[runs.k > 0].unique().tolist())
    if len(ks) > 1:
        sim = json.loads(args.sim.read_text()) if args.sim else None
        fig_k_sweep(summary, sim, ks, args.results / "fig_k_sweep.png")


if __name__ == "__main__":
    main()
