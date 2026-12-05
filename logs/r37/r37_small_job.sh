#!/bin/bash
# usage: r37_small_job.sh <config>  (gg99, rna13b, g02, s01 control; all cheap)
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
export TRELLIS_CWP_BUILD=/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /coc/flash10/ksingara3/Chunking-Cobweb
c=$1; st=0
for a in "gg99 1" "gg99 2" "gg99 3" "rna13b 1" "rna13b 2" "rna13b 3" "rna13b 4" "g02 1" "g02 2" "g02 3" "s01 adult control" "s01 child control"; do
  python experiments/v3/diag/r240_r37_run.py $c $a || st=1
done
echo "end $(date) status $st"; exit $st
