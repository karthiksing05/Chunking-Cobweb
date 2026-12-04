#!/bin/bash
# usage: r30_job.sh <args to r240_r30.py>
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /coc/flash10/ksingara3/Chunking-Cobweb
echo "host $(hostname) start $(date)"
python experiments/v3/diag/r240_r30.py "$@"
st=$?
echo "end $(date) status $st"
exit $st
