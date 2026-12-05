#!/bin/bash
# usage: r33_mech.sh <cell>
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
export TRELLIS_CWP_BUILD=/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /coc/flash10/ksingara3/Chunking-Cobweb
echo "host $(hostname) start $(date) mech $1"
python experiments/v3/diag/r240_r33_mech.py $1 experiments/v3/results/story_gen/r240/r33/mech/$1.json 48 49 56 57 54 55 62 63
echo "end $(date)"
