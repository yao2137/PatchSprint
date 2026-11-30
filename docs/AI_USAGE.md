# AI Usage and Original Prompt Records

The course requires all AI prompts, including research, explanations, coding, debugging, and result analysis. Summaries can support an index but do not replace original records.

## Current State

All AI-assisted work on this project that is known to this repository happened in Claude Code sessions, and their transcripts are stored on the development machine. `patchsprint/scripts/export_prompts.py` extracts every human-written prompt, and the user's answers to the assistant's questions, into one Markdown file:

```bash
cd patchsprint
.venv/bin/python scripts/export_prompts.py --out <file outside the repository>
```

An export on 2026-11-29 found 25 prompts in 3 sessions. With `--responses` the export also includes the assistant's final message of each turn, which is the basis of the response summaries in the report.

Open points:

- The prompts are written in Chinese. Under the English-only policy (`DECISIONS.md` D005) the export is not committed. The report's Appendix C gives every prompt in English translation with a summary of the key response (user decision of 2026-11-27, D010); the translations were made with the same assistant and are labeled as such.
- The export contains personal details such as an HPC login name. Review it before publishing.
- If any other AI tool was used (for example a chat assistant in a browser), its prompts are not in these transcripts and must be added by hand.

## Recording Process

- Preserve original conversations with dates and the tool/model when known.
- Use `docs/ai-prompts/` for English records. Keep non-English originals in a separate external archive so the repository remains English-only; an English translation must be labeled and must not replace its original.
- Retain user inputs, attachment references, and relevant responses so adopted suggestions remain traceable.
- Record what was accepted, modified, or rejected and how generated code or conclusions were verified.
- Check personal information and credentials before publication. Manage complete private records separately from the public index when necessary.

## Index

| Date | Tool/model | Purpose | Original record location | Adopted content and verification |
| --- | --- | --- | --- | --- |
| 2026-10-16 | Claude Code, claude-opus-5-5 | Topic selection, project design discussion, proposal draft, trace-replay script, review of the context document | Local transcript `64f3fd3b-6dff-4673-9762-ce8ed8e1f1fa` (12 prompts) | Project direction (D001), scaffold, `PROJECT_CONTEXT.md`, proposal, `analysis/copy_upper_bound.py`; the replay has 7 tests |
| 2026-10-24 | Claude Code, claude-opus-5-5 | HPC environment setup, GitHub synchronization, dependency pin | Local transcript `b1a1d2db-0ba1-4c93-a891-2355ec86a702` (5 prompts) | Initial commit and remote; the HPC environment was not used for any result in this repository |
| 2026-11-27 | Claude Code, claude-fable-5-2 | Scope reduction, engine, benchmark, application, experiments E004 to E006, report, slides | Local transcript `8bc76472-f169-41d2-b8a7-45d9bd8d9a34` (8 prompts and 3 sets of answers when the report was built; entries C.17 to C.27 of the report) | D006 to D010, all code under `patchsprint/`, `report/`, `presentation/`; verification listed in `STATUS.md` |

Update the index after meaningful AI-assisted work. Do not reconstruct or fabricate missing historical prompts.
