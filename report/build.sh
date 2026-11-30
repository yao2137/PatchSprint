#!/usr/bin/env bash
# Build PatchSprint_Report.pdf from the benchmark result files.
#   1. make_numbers.py writes numbers.tex and tables/ from the results.
#   2. pdflatex runs twice.
#   3. The script fails if the main text (everything before "References") exceeds 8 pages.
set -euo pipefail
cd "$(dirname "$0")"
PY=../patchsprint/.venv/bin/python
"$PY" make_numbers.py "$@"
pdflatex -interaction=nonstopmode -halt-on-error report.tex > build.log
pdflatex -interaction=nonstopmode -halt-on-error report.tex >> build.log
if grep -q "??" numbers.tex; then echo "WARNING: numbers.tex still contains ?? placeholders"; fi
if grep -qE "LaTeX Warning: (Reference|Citation) .* undefined" <(tail -n 400 build.log); then
  echo "WARNING: undefined references or citations"; fi
total=$(pdfinfo report.pdf | awk '/^Pages/ {print $2}')
refs=0
for i in $(seq 1 "$total"); do
  if pdftotext -f "$i" -l "$i" report.pdf - | grep -qx "References"; then refs=$i; break; fi
done
main=$((refs - 1))
echo "report.pdf: $total pages; main text $main pages (limit 8); references start on page $refs"
if [ "$main" -gt 8 ]; then echo "ERROR: main text exceeds 8 pages"; exit 1; fi
if grep -q "??" numbers.tex; then echo "ERROR: unresolved numbers; PatchSprint_Report.pdf not written"; exit 1; fi
cp report.pdf PatchSprint_Report.pdf
echo "wrote PatchSprint_Report.pdf"
