"""Cross-check the engine against the trace replay.

For every benchmark row of a PatchSprint proposer, replay the proposer on the
tokens the model actually produced. Forward passes, drafted tokens, and accepted
tokens must equal what the engine recorded. If they do, the replay is an exact
model of the engine's step counts, and any gap between replay numbers on
reference solutions and measured numbers comes from the model's output alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from copy_upper_bound import replay  # noqa: E402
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
    print(f"{checked} rows checked, {len(mismatches)} mismatches")
    for m in mismatches[:20]:
        print("  replay vs engine (passes, drafted, accepted):", *m)
    sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main()
