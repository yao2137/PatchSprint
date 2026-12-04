"""PatchSprint demo: edit a Python file with a natural-language instruction.

The edit is generated twice with the same model and the same greedy rule: once
with draft verification (PatchSprint) and once token by token (standard
decoding), so the page can show both the result and where the time went.

    python app.py [--model Qwen/Qwen2.5-Coder-1.5B-Instruct] [--port 7860]
"""

from __future__ import annotations

import argparse
import difflib
import html
import time
from pathlib import Path

import gradio as gr
import torch

from engine import DEFAULT_MODEL, FENCE, EditResult, Editor

METHODS = {
    "Hybrid": "hybrid",   # pointer with n-gram fallback; the default
    "Pointer": "pointer",
    "N-gram": "ngram",
}

WEATHER = '''import json
import urllib.request


class WeatherClient:
    def __init__(self, base_url):
        self.base_url = base_url

    def current(self, city):
        url = f"{self.base_url}/current?city={city}"
        with urllib.request.urlopen(url) as response:
            return json.load(response)

    def forecast(self, city, days):
        url = f"{self.base_url}/forecast?city={city}&days={days}"
        with urllib.request.urlopen(url) as response:
            return json.load(response)

    def temperature(self, city):
        return self.current(city)["temperature"]

    def will_rain(self, city, days=1):
        forecast = self.forecast(city, days)
        return any(day["rain"] > 0 for day in forecast["days"])

    def warmest_day(self, city, days=7):
        forecast = self.forecast(city, days)
        return max(forecast["days"], key=lambda day: day["high"])["date"]
'''

INVENTORY = '''class Inventory:
    def __init__(self):
        self.stock = {}

    def add(self, item, quantity):
        self.stock[item] = self.stock.get(item, 0) + quantity

    def remove(self, item, quantity):
        self.stock[item] = self.stock[item] - quantity

    def count(self, item):
        return self.stock.get(item, 0)

    def items(self):
        return sorted(self.stock)

    def total(self):
        return sum(self.stock.values())

    def report(self):
        lines = []
        for item in self.items():
            lines.append(f"{item}: {self.stock[item]}")
        return "\\n".join(lines)
'''

EXAMPLES = {
    "Weather client: timeout": (
        WEATHER,
        "Add a `timeout` parameter with a default of 10 seconds to `__init__`, store it on the instance, "
        "and pass it to every `urlopen` call.",
    ),
    "Inventory: validation": (
        INVENTORY,
        "In `remove`, raise a ValueError if the item is not in stock or if the quantity is larger than "
        "the current stock.",
    ),
}
CANITEDIT = Path(__file__).parent / "data/raw/canitedit/test-00000-of-00001.parquet"
# Extra examples, offered only if the CanItEdit benchmark file exists at the path above: three edits
# with a large speedup, and one hard case (34_oop_refactor) that is mostly new code, so little can be copied.
CANITEDIT_PICKS = ("96_distribution_clustering", "16_interpreter", "106_conways_game", "34_oop_refactor")

CSS = """
.ps-mono { font-family: var(--font-mono); font-size: 12px; line-height: 1.5; white-space: pre;
           overflow-x: auto; padding: 12px; border: 1px solid var(--border-color-primary);
           border-radius: 8px; background: var(--background-fill-secondary); color: var(--body-text-color); }
.ps-mono > div { min-width: max-content; }
.ps-add { background: rgba(46, 160, 67, 0.22); }
.ps-del { background: rgba(248, 81, 73, 0.22); }
.ps-hunk { color: var(--body-text-color-subdued); }
.ps-copied { background: rgba(46, 160, 67, 0.22); border-radius: 2px; }
.ps-written { background: rgba(240, 160, 30, 0.40); border-radius: 2px; }
.ps-legend { margin-bottom: 8px; font-size: 13px; color: var(--body-text-color); }
.ps-legend span { padding: 1px 6px; margin-right: 10px; }
.ps-cards { display: flex; gap: 10px; flex-wrap: wrap; }
.ps-card { flex: 1 1 150px; padding: 10px 14px; border: 1px solid var(--border-color-primary);
           border-radius: 8px; background: var(--background-fill-secondary); color: var(--body-text-color); }
.ps-card .ps-title { font-size: 13px; color: var(--body-text-color-subdued); }
.ps-card .ps-big { font-size: 26px; font-weight: 600; margin: 0; }
.ps-card .ps-sub { font-size: 13px; }
.ps-card.ps-win { border-color: rgba(46, 160, 67, 0.8); }
.ps-warn { color: #d1242f; font-weight: 600; }
.ps-run { align-self: flex-end; }
"""


def load_examples() -> dict[str, tuple[str, str]]:
    examples = dict(EXAMPLES)
    if CANITEDIT.exists():
        import pandas as pd

        data = pd.read_parquet(CANITEDIT).set_index("full_name")
        for name in CANITEDIT_PICKS:
            if name in data.index:
                examples[f"CanItEdit: {name}"] = (data.before[name], data.instruction_descriptive[name])
    return examples


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def diff_html(before: str, after: str) -> str:
    # Two lines of context keep the first change near the top; the file-name header adds nothing in a one-file tool.
    lines = list(difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=2))[2:]
    if not lines:
        return '<div class="ps-mono">No changes.</div>'
    rows = []
    for line in lines:
        kind = "ctx"
        if line.startswith("@@"):
            kind = "hunk"
        elif line.startswith("+"):
            kind = "add"
        elif line.startswith("-"):
            kind = "del"
        rows.append(f'<div class="ps-{kind}">{html.escape(line) or "&nbsp;"}</div>')
    return f'<div class="ps-mono">{"".join(rows)}</div>'


def provenance_html(editor: Editor, result: EditResult) -> str:
    """The edited file with each token marked as copied (verified draft) or written by the model."""
    tokens, mask = result.tokens, result.copied_mask()
    if result.complete:  # the last token only closes the code block
        tokens, mask = tokens[:-1], mask[:-1]
    spans, start = [], 0
    for i in range(1, len(tokens) + 1):
        if i == len(tokens) or mask[i] != mask[start]:
            text = editor.tokenizer.decode(tokens[start:i], skip_special_tokens=True)
            if i == len(tokens):
                text = text.rstrip("`").rstrip()
            kind = "copied" if mask[start] else "written"
            spans.append(f'<span class="ps-{kind}">{html.escape(text)}</span>')
            start = i
    legend = (
        '<div class="ps-legend"><span class="ps-copied">copied from the original, verified by the model</span>'
        '<span class="ps-written">written by the model</span></div>'
    )
    return f'{legend}<div class="ps-mono">{"".join(spans)}</div>'


def card(title: str, result: EditResult | None, running: bool, win: bool = False) -> str:
    if result is None:
        body = '<div class="ps-big">&ndash;</div><div class="ps-sub">waiting</div>'
    else:
        state = "running&hellip;" if running else f"{result.tokens_per_second:.0f} tokens/s"
        body = (
            f'<div class="ps-big">{result.seconds:.1f} s</div>'
            f'<div class="ps-sub">{len(result.tokens)} tokens in {result.forward_passes} passes<br>{state}</div>'
        )
    return f'<div class="ps-card{" ps-win" if win else ""}"><div class="ps-title">{title}</div>{body}</div>'


def stats_html(fast: EditResult | None, slow: EditResult | None, phase: str, problem: str = "") -> str:
    cards = [
        card("PatchSprint", fast, running=phase == "fast", win=phase == "done"),
        card("Standard decoding", slow, running=phase == "slow"),
    ]
    if phase == "done" and fast and slow:
        copied = fast.accepted / max(len(fast.tokens), 1)
        split = next((i for i, (a, b) in enumerate(zip(fast.tokens, slow.tokens)) if a != b), None)
        if split is None and len(fast.tokens) == len(slow.tokens):
            note = "identical output"
        else:  # possible in half precision: batched and one-token passes round differently at a near-tie
            at = min(len(fast.tokens), len(slow.tokens)) if split is None else split
            note = f'<span class="ps-warn">output differs from token {at} (rounding at a near-tie)</span>'
        cards.append(
            f'<div class="ps-card ps-win"><div class="ps-title">Result</div>'
            f'<div class="ps-big">{slow.seconds / fast.seconds:.1f}&times; faster</div>'
            f'<div class="ps-sub">{note}<br>{copied:.0%} of tokens copied</div></div>'
        )
    warn = f'<div class="ps-warn">Not started: {html.escape(problem)}</div>' if problem else ""
    if phase != "fast" and fast and not fast.complete:
        warn = '<div class="ps-warn">The output hit the length limit and is incomplete. Do not apply it.</div>'
    return f'<div class="ps-cards">{"".join(cards)}</div>{warn}'


def throttled(stream, interval: float = 0.15):
    """Pass through at most one item per interval so page updates do not slow decoding."""
    last, item = time.perf_counter(), None
    for item in stream:
        if time.perf_counter() - last >= interval:
            last = time.perf_counter()
            yield item
    if item is not None:
        yield item  # always deliver the final state


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


def check_input(editor: Editor, code: str, instruction: str) -> str:
    """Reason why a request cannot run, or an empty string if it can."""
    if not code.strip() or not instruction.strip():
        return "Provide both a Python file and an instruction."
    if FENCE in code:
        return "Files that contain a triple backtick are not supported: the code fence marks the end of the edited file."
    needed = len(editor.prompt_ids(code, instruction)) + editor.default_max_new_tokens(code)
    limit = editor.model.config.max_position_embeddings
    if needed > limit:
        return f"The file is too long for this model: {needed} tokens needed, {limit} available."
    return ""


def build(editor: Editor) -> gr.Blocks:
    examples = load_examples()
    first_code, first_instruction = next(iter(examples.values()))

    def run(code: str, instruction: str, method_label: str, k: int, compare: bool):
        keep = gr.skip()
        problem = check_input(editor, code, instruction)
        if problem:  # nothing is sent to the model; the reason stays visible in the result panel
            gr.Warning(problem)
            yield keep, keep, keep, stats_html(None, None, "idle", problem), keep
            return
        method = METHODS[method_label]

        fast = None
        stream = editor.stream(code, instruction, method=method, k=int(k))
        for fast in throttled(stream):
            yield editor.extract_code(fast.tokens), keep, keep, stats_html(fast, None, "fast"), keep
        phase = "slow" if compare else "done"
        # The finished edit, with the file it was made from, for "Continue with the edited file".
        finished = {"source": code, "code": fast.code, "complete": fast.complete}
        yield fast.code, diff_html(code, fast.code), provenance_html(editor, fast), stats_html(fast, None, phase), finished
        if not compare:
            return

        slow = None
        stream = editor.stream(code, instruction, method="plain")
        for slow in throttled(stream):
            yield keep, keep, keep, stats_html(fast, slow, "slow"), keep
        yield keep, keep, keep, stats_html(fast, slow, "done"), keep

    def continue_editing(current: str, finished: dict | None):
        """Load the edited file as the new original, so that the next instruction builds on it."""
        keep = gr.skip()
        if not finished:
            gr.Warning("Run an edit first.")
        elif current.rstrip() == finished["code"].rstrip():
            gr.Info("The edited file is already loaded.")
        elif not finished["complete"]:
            gr.Warning("The last output hit the length limit and is incomplete, so it cannot be used.")
        elif current.rstrip() != finished["source"].rstrip():
            gr.Warning("The original file was changed after this edit was generated. Run the edit again.")
        else:
            return finished["code"], ""
        return keep, keep

    with gr.Blocks(title="PatchSprint") as demo:
        gr.Markdown(
            "# PatchSprint\n"
            "Edit a Python file with a natural-language instruction. Most of an edited file is copied from "
            "the original, so PatchSprint drafts the next tokens from the original file and lets the model "
            "verify a whole draft in one forward pass. The model still decides every token.\n\n"
            f"Model: `{editor.model_id}` on `{editor.device}` in `{str(editor.dtype).removeprefix('torch.')}`."
        )
        with gr.Row():
            with gr.Column():
                with gr.Row():
                    example = gr.Dropdown(list(examples), value=next(iter(examples)), label="Example", scale=5, min_width=200)
                    method = gr.Dropdown(list(METHODS), value=next(iter(METHODS)), label="Draft source", scale=3, min_width=140)
                    k = gr.Slider(1, 32, value=16, step=1, label="Draft length", scale=4, min_width=170)
                with gr.Row(equal_height=False):
                    instruction = gr.Textbox(first_instruction, label="Instruction", lines=2, scale=5)
                    button = gr.Button("Edit file", variant="primary", scale=1, min_width=110, elem_classes="ps-run")
                code = gr.Code(first_code, language="python", label="Original file", lines=12, max_lines=14)
                with gr.Row(equal_height=True):
                    compare = gr.Checkbox(True, label="Compare with standard decoding", scale=1)
                    proceed = gr.Button("Continue with the edited file", scale=1, min_width=260)
            with gr.Column():
                stats = gr.HTML(stats_html(None, None, "idle"))
                with gr.Tab("Diff"):
                    diff = gr.HTML('<div class="ps-mono">Run an edit to see the diff.</div>')
                with gr.Tab("Edited file"):
                    edited = gr.Code(language="python", label="Edited file", lines=18, max_lines=28)
                with gr.Tab("Where the speed comes from"):
                    provenance = gr.HTML('<div class="ps-mono">Run an edit to see which tokens were copied.</div>')

        finished = gr.State(None)  # the last finished edit and the file it was made from
        example.change(lambda name: examples[name], example, [code, instruction])
        proceed.click(continue_editing, [code, finished], [code, instruction])
        button.click(run, [code, instruction, method, k, compare], [edited, diff, provenance, stats, finished],
                     show_progress="minimal")
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, choices=["float16", "bfloat16", "float32"],
                    help="default: float16 on a GPU, float32 on CPU")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    editor = Editor(args.model, device=args.device, dtype=getattr(torch, args.dtype) if args.dtype else None)
    for method in ("plain", "hybrid"):  # warm up both code paths before the first request
        editor.edit("def add(a, b):\n    return a + b\n", "Add a function sub that subtracts.", method=method)
    build(editor).launch(server_port=args.port, theme=gr.themes.Soft(), css=CSS)


if __name__ == "__main__":
    main()
