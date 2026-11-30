"""Soft gray charts for the slides, drawn from the benchmark result files.

    ../patchsprint/.venv/bin/python make_charts.py [--results <dir>]

Form: emphasis. PatchSprint's own methods are dark gray, reference methods are
light gray, and every bar or point carries its value, so nothing depends on color.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
# Same neutral palette as build_slides.js: charcoal ink, no pure black.
INK, DARK, LIGHT, MUTED, RULE = "#2f3237", "#4a4e55", "#c5c9cf", "#7a7f87", "#e6e8eb"
NAMES = {
    "plain": "Standard greedy decoding",
    "hf_greedy": "Transformers generate (greedy)",
    "hf_pld_k16": "Transformers prompt lookup",
    "ngram_k16": "N-gram lookup, this engine",
    "pointer_k16": "PatchSprint pointer",
    "hybrid_k16": "PatchSprint hybrid",
}
OURS = {"pointer_k16", "hybrid_k16"}

plt.rcParams.update({"font.family": "Arial", "font.size": 15, "axes.edgecolor": LIGHT, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def chart_copy(upper: Path) -> None:
    values = 100 * pd.read_csv(upper / "per_problem.csv").copy_frac_m8
    fig, ax = plt.subplots(figsize=(11.5, 4.0))
    ax.hist(values, bins=range(0, 105, 5), color=LIGHT, edgecolor="white", linewidth=2)
    ax.axvline(values.median(), color=DARK, linewidth=2)
    ax.text(values.median() - 1.5, ax.get_ylim()[1] * 0.93, f"median {values.median():.0f}%", ha="right", color=INK)
    ax.set_xlabel("Output tokens copied from the original file (%)")
    ax.set_ylabel("Problems")
    ax.set_xlim(0, 100)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.grid(axis="y", color=RULE, linewidth=0.8)
    ax.set_axisbelow(True)
    save(fig, "chart_copy.png")


def chart_speedup(summary: dict) -> None:
    configs = sorted((c for c in NAMES if c in summary), key=lambda c: summary[c]["speedup_total"])
    values = [summary[c]["speedup_total"] for c in configs]
    fig, ax = plt.subplots(figsize=(11.5, 4.0))
    ax.barh(range(len(configs)), values, height=0.62, color=[DARK if c in OURS else LIGHT for c in configs])
    ax.set_yticks(range(len(configs)), [NAMES[c] for c in configs])
    for i, c in enumerate(configs):
        ax.text(values[i] + max(values) * 0.012, i, f"{values[i]:.2f}x   {summary[c]['tokens_per_second']:.0f} tokens/s",
                va="center", color=INK)
    ax.set_xlim(0, max(values) * 1.33)
    ax.set_xlabel("End-to-end speedup over standard greedy decoding")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=RULE, linewidth=0.8)
    ax.set_axisbelow(True)
    save(fig, "chart_speedup.png")


def chart_sweep(summary: dict) -> None:
    ks = [k for k in (4, 8, 16, 32) if f"hybrid_k{k}" in summary]
    ys = [summary[f"hybrid_k{k}"]["speedup_total"] for k in ks]
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    ax.plot(range(len(ks)), ys, color=DARK, linewidth=3, marker="o", markersize=10)
    for i, y in enumerate(ys):
        ax.annotate(f"{y:.2f}x", (i, y), xytext=(0, 12), textcoords="offset points", ha="center", color=INK)
    ax.set_xticks(range(len(ks)), [str(k) for k in ks])
    ax.set_xlim(-0.4, len(ks) - 0.6)
    ax.set_ylim(0, max(ys) * 1.22)
    ax.set_xlabel("Draft length k (tokens per forward pass)")
    ax.set_ylabel("End-to-end speedup")
    ax.grid(axis="y", color=RULE, linewidth=0.8)
    ax.set_axisbelow(True)
    save(fig, "chart_sweep.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "patchsprint/results/bench_1.5b_float16")
    ap.add_argument("--upper", type=Path, default=ROOT / "patchsprint/results/upper_bound")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    summary = json.loads((args.results / "summary.json").read_text())
    chart_copy(args.upper)
    chart_speedup(summary)
    chart_sweep(summary)
    print("charts ->", OUT)


if __name__ == "__main__":
    main()
