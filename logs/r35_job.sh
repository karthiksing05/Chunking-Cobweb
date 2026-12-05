#!/bin/bash
# R35 job. usage: r35_job.sh psych <cell> <outroot> i1 i2 ... | agg
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
export TRELLIS_CWP_BUILD=/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /coc/flash10/ksingara3/Chunking-Cobweb
echo "host $(hostname) start $(date) $*"
T=$1; shift
case $T in
  psych) CELL=$1; OR=$2; shift 2; python experiments/v3/diag/r240_r35_psych.py $CELL $OR "$@" ;;
  agg) python experiments/v3/diag/r240_r35_agg.py ;;
esac
echo "end $(date)"
