"""Cross-check the engine against the trace replay, and measure how much the outputs copy.

For every benchmark row of a PatchSprint proposer, replay the proposer on the
tokens the model actually produced. Forward passes, drafted tokens, and accepted
tokens must equal what the engine recorded. If they do, the replay is an exact
model of the engine's step counts, and any gap between replay numbers on
reference solutions and measured numbers comes from the model's output alone.

The script also writes alignment.json: the share of output tokens that align with
the original file, for the model's outputs (standard decoding) and for the
reference solutions, and the number of problems the model returned unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from copy_upper_bound import matching_blocks, replay  # noqa: E402
from proposers import PROPOSERS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="directory with runs.jsonl and meta.json")
    ap.add_argument("--data", type=Path, default=Path("data/raw/canitedit/test-00000-of-00001.parquet"))
    args = ap.parse_args()

    meta = json.loads((args.results / "meta.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(meta["model"])
    before = pd.read_parquet(args.data).set_index("id").before
    rows = [json.loads(line) for line in (args.results / "runs.jsonl").read_text().splitlines()]

    checked, mismatches = 0, []
    for r in rows:
        if r["method"] not in ("ngram", "pointer", "hybrid") or not r["complete"]:
            continue
        source = tokenizer.encode(before[r["problem_id"]].rstrip() + "\n", add_special_tokens=False)
        stats = replay(r["tokens"], PROPOSERS[r["method"]](source), r["k"])
        checked += 1
        if (stats.steps, stats.proposed, stats.accepted) != (r["forward_passes"], r["drafted"], r["accepted"]):
            mismatches.append((r["name"], r["config"], (stats.steps, stats.proposed, stats.accepted),
                               (r["forward_passes"], r["drafted"], r["accepted"])))
    data = pd.read_parquet(args.data).set_index("id")
    encode = lambda text: tokenizer.encode(text.rstrip() + "\n", add_special_tokens=False)  # noqa: E731
    model, reference, unchanged = [0, 0], [0, 0], 0
    for r in rows:
        if r["config"] != "plain":
            continue
        row = data.loc[r["problem_id"]]
        source = encode(row.before)
        for total, output in ((model, encode(r["code"])), (reference, encode(row.after))):
            total[0] += sum(size for _, _, size in matching_blocks(source, output))
            total[1] += len(output)
        unchanged += r["code"].strip() == row.before.strip()
    alignment = {"model_aligned_pct": 100 * model[0] / model[1], "reference_aligned_pct": 100 * reference[0] / reference[1],
                 "unchanged_outputs": unchanged}
    (args.results / "alignment.json").write_text(json.dumps(alignment, indent=2))
    print("alignment:", json.dumps(alignment))

    (args.results / "replay_check.json").write_text(json.dumps({"checked": checked, "mismatches": len(mismatches)}))
    print(f"{checked} rows checked, {len(mismatches)} mismatches")
    for m in mismatches[:20]:
        print("  replay vs engine (passes, drafted, accepted):", *m)
    sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main()
