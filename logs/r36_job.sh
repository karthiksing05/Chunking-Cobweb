#!/bin/bash
# usage: r36_job.sh <args to r240_r36.py>   (SNML build for ALL R36 jobs)
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
export TRELLIS_CWP_BUILD=/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /coc/flash10/ksingara3/Chunking-Cobweb
echo "host $(hostname) start $(date)"
python experiments/v3/diag/r240_r36.py "$@"
st=$?
echo "end $(date) status $st"
exit $st
