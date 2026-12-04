"""Are the token differences in a half-precision benchmark run near-ties?

For every problem in which some configuration's output differs from standard
decoding, this script takes the first differing position and measures, in
float32, the gap between the logits of the two tokens that were chosen there.
A gap of a few hundredths is within the rounding error of float16 (about 0.02
per logit on the development machine) and means that rounding, not the
decoding logic, decided the token.

    python analysis/near_ties.py --results results/bench_1.5b_float16 --control results/bench_1.5b_float32

With --control (a float32 run of the same problems) the script also records
which of the two tokens standard decoding chooses in float32.

Writes near_ties.json into the results directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import Editor  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--control", type=Path, default=None, help="results directory of a float32 run")
    ap.add_argument("--data", type=Path, default=Path("data/raw/canitedit/test-00000-of-00001.parquet"))
    args = ap.parse_args()

    meta = json.loads((args.results / "meta.json").read_text())
    rows = [json.loads(line) for line in (args.results / "runs.jsonl").read_text().splitlines()]
    plain = {r["problem_id"]: r for r in rows if r["config"] == "plain"}
    data = pd.read_parquet(args.data).set_index("id")

    # First differing position per problem, with the token each side chose there.
    cases: dict[int, dict] = {}
    for r in rows:
        ref = plain[r["problem_id"]]["tokens"]
        split = next((i for i, (a, b) in enumerate(zip(r["tokens"], ref)) if a != b), None)
        if split is None:
            continue
        case = cases.setdefault(r["problem_id"], {"name": r["name"], "position": split, "plain_token": ref[split],
                                                   "other_token": r["tokens"][split], "configs": []})
        if split != case["position"] or r["tokens"][split] != case["other_token"]:
            raise SystemExit(f"{r['name']}: configurations differ at more than one position or token; inspect by hand")
        case["configs"].append(r["config"])

    editor = Editor(meta["model"], dtype=torch.float32)
    for problem_id, case in cases.items():
        row = data.loc[problem_id]
        prompt = editor.prompt_ids(row.before, getattr(row, f"instruction_{meta['instruction']}"))
        ids = torch.tensor([prompt + plain[problem_id]["tokens"][: case["position"]]], device=editor.model.device)
        with torch.inference_mode():
            logits = editor.model(input_ids=ids).logits[0, -1].float().cpu()
        top = torch.topk(logits, 2)
        case["float32_top2"] = [editor.tokenizer.decode([i]) for i in top.indices.tolist()]
        case["float32_top2_ids"] = top.indices.tolist()
        case["float32_gap"] = float(top.values[0] - top.values[1])
        # Gap between the two tokens that were actually chosen (plain minus the other).
        case["float32_plain_minus_other"] = float(logits[case["plain_token"]] - logits[case["other_token"]])
        case["plain_text"], case["other_text"] = (editor.tokenizer.decode([case[k]]) for k in ("plain_token", "other_token"))
        print(f"{case['name']:28s} pos {case['position']:4d}  {case['plain_text']!r} vs {case['other_text']!r}  "
              f"float32 logit difference {case['float32_plain_minus_other']:+.4f}  ({len(case['configs'])} configurations)")

    if args.control:
        control = {}
        for line in (args.control / "runs.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["config"] == "plain":
                control[r["problem_id"]] = r["tokens"]
        for problem_id, case in cases.items():
            tokens = control[problem_id]
            same_prefix = tokens[: case["position"]] == plain[problem_id]["tokens"][: case["position"]]
            token = tokens[case["position"]] if same_prefix and len(tokens) > case["position"] else None
            case["float32_plain_choice"] = {case["plain_token"]: "same as float16 standard decoding",
                                            case["other_token"]: "the other token"}.get(token, "neither")
        differing = sum(control[k] != plain[k]["tokens"] for k in control)
        print(f"standard decoding, float32 vs this run: outputs differ in {differing} problems; at the listed positions "
              f"float32 chooses: {[c['float32_plain_choice'] for c in cases.values()]}")

    out = {"dtype": "float32", "cases": list(cases.values())}
    if args.control:
        out["plain_outputs_differing_from_float32"] = differing
    (args.results / "near_ties.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"{len(cases)} problems -> {args.results / 'near_ties.json'}")


if __name__ == "__main__":
    main()
