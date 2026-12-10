#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
/nethome/ksingara3/flash/miniconda3/envs/trellis/bin/python make_figures.py
/nethome/ksingara3/flash/miniconda3/envs/tex/bin/tectonic main.tex
echo "Built $(pwd)/main.pdf"
