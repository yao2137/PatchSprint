"""Export every prompt the user typed in Claude Code sessions of this project.

The course requires all AI prompts in the report. Claude Code stores each session
as a JSON-lines transcript; this script extracts the human-written messages (and
the user's answers to the assistant's questions) in order, in their original
language, and writes them to one Markdown file. With --responses, each prompt is
followed by the assistant's final message of that turn, cut to a length limit.

    python scripts/export_prompts.py --out <file.md> [--responses] [--transcripts <dir>]

Review the output for personal information before publishing it.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_TRANSCRIPTS = Path.home() / ".claude" / "projects" / str(REPO).replace("/", "-")
REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)
NOT_HUMAN = ("<task-notification>", "[SYSTEM NOTIFICATION", "[Request interrupted", "<command-name>", "<local-command",
             "<agent-message")


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def prompts_in(path: Path) -> tuple[list[list[str]], set[str]]:
    """Return [[timestamp, kind, text, final_reply]] and the model ids seen in one transcript."""
    items, models = [], set()
    for line in path.read_text().splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        message = entry.get("message") or {}
        if entry.get("type") == "assistant" and not entry.get("isSidechain"):
            if not (message.get("model") or "<").startswith("<"):
                models.add(message["model"])
            reply = text_of(message.get("content", "")).strip()
            if reply and items:
                items[-1][3] = reply  # the last text message of the turn is its final reply
        attachment = entry.get("attachment")
        if entry.get("type") == "attachment" and isinstance(attachment, dict) and not entry.get("isSidechain"):
            # A message the user typed while the assistant was still working on the previous one.
            # Task notifications and subagent reports use the same entry type; they are not human turns.
            human = attachment.get("commandMode") == "prompt" and not attachment.get("isMeta")
            if attachment.get("type") == "queued_command" and human:
                text = text_of(attachment.get("prompt", "")).strip()
                if text and not text.startswith(NOT_HUMAN):
                    items.append([entry.get("timestamp", ""), "prompt", text, ""])
            continue
        if entry.get("type") != "user" or entry.get("isMeta") or entry.get("isSidechain"):
            continue
        result = entry.get("toolUseResult")
        if isinstance(result, dict) and result.get("answers"):
            answers = "\n".join(f"- {q} -> {a}" for q, a in result["answers"].items())
            items.append([entry.get("timestamp", ""), "answer", answers, ""])
            continue
        origin = entry.get("origin")
        if isinstance(origin, dict) and origin.get("kind") not in (None, "human"):
            continue
        text = REMINDER.sub("", text_of(message.get("content", ""))).strip()
        if text and not text.startswith(NOT_HUMAN):
            items.append([entry.get("timestamp", ""), "prompt", text, ""])
    return items, models


def fenced(text: str) -> list[str]:
    fence = "`" * max(4, max((len(m) for m in re.findall(r"`+", text)), default=0) + 1)
    return [fence + "text", text, fence]


def local(timestamp: str) -> str:
    try:
        return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M %Z")
    except ValueError:
        return timestamp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transcripts", type=Path, default=DEFAULT_TRANSCRIPTS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--responses", action="store_true", help="include the assistant's final message of each turn")
    ap.add_argument("--response-chars", type=int, default=3000, help="cut each response to this many characters")
    args = ap.parse_args()

    sessions = []
    for path in args.transcripts.glob("*.jsonl"):
        items, models = prompts_in(path)
        if items:
            sessions.append((items[0][0], path.stem, items, models))
    sessions.sort()

    lines = ["# AI Prompt Records", "", "Tool: Claude Code. Prompts are reproduced in their original language, in order.", ""]
    total = 0
    for n, (_, session_id, items, models) in enumerate(sessions, 1):
        lines += [f"## Session {n}: {local(items[0][0])[:10]}", "",
                  f"Session id `{session_id}`. Models: {', '.join(sorted(models)) or 'unknown'}.", ""]
        for i, (timestamp, kind, text, reply) in enumerate(items, 1):
            title = "Prompt" if kind == "prompt" else "Answers to the assistant's questions"
            lines += [f"### {title} {n}.{i} ({local(timestamp)})", "", *fenced(text), ""]
            if args.responses and reply:
                cut = reply if len(reply) <= args.response_chars else reply[: args.response_chars] + "\n[cut]"
                lines += [f"Assistant's final message {n}.{i}:", "", *fenced(cut), ""]
            total += kind == "prompt"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines))
    print(f"{len(sessions)} sessions, {total} prompts -> {args.out}")


if __name__ == "__main__":
    main()
