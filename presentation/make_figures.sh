#!/usr/bin/env bash
# Render the report's diagrams as images for the slides (charcoal ink, sans-serif).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build figures
cd build
for f in pipeline step; do
  pdflatex -interaction=nonstopmode -halt-on-error -jobname=$f "\def\figfile{../../report/figures/$f}\input{../tex/fig.tex}" > $f.log
  pdftoppm -r 400 -png -singlefile $f.pdf ../figures/$f
done
pdflatex -interaction=nonstopmode -halt-on-error -jobname=sample ../tex/sample_wrap.tex > sample.log
pdftoppm -r 400 -png -singlefile sample.pdf ../figures/sample
echo "figures -> $(cd ../figures && pwd)"
