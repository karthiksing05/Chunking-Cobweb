#!/bin/bash
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
export TRELLIS_CWP_BUILD=/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml
cd /coc/flash10/ksingara3/Chunking-Cobweb
python experiments/v3/diag/r240_r34_agg.py "$@"
