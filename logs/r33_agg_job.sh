#!/bin/bash
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
cd /coc/flash10/ksingara3/Chunking-Cobweb
python experiments/v3/diag/r240_r33_agg.py "$@"
