#!/usr/bin/env bash
# Builds the R3 figures, .tex -> .svg and .png (300 dpi, as the figures in results/figures).
# The style is figures/arch_style.tex, shared with the F0 figures.
# Needs tectonic (set TECTONIC to its path) or pdflatex, and pdftocairo (poppler-utils).
# The PDF files and the logs stay in a temporary folder.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
tectonic=${TECTONIC:-tectonic}
for f in r3_network r3_system r3_pe r3_stop_rule; do
    if command -v "$tectonic" > /dev/null; then
        "$tectonic" --chatter minimal --outdir "$tmp" "$f.tex"
    else
        pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$tmp" "$f.tex" > /dev/null
    fi
    pdftocairo -svg "$tmp/$f.pdf" "$f.svg"
    pdftocairo -png -r 300 -singlefile "$tmp/$f.pdf" "$f"
done
ls -l r3_*.svg r3_*.png
