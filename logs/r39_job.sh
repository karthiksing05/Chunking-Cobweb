#!/bin/bash
# R39 job. usage: r39_job.sh psych <cell> <exp> <outroot> i1 i2 ... | agg
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
export TRELLIS_CWP_BUILD=/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /coc/flash10/ksingara3/Chunking-Cobweb
echo "host $(hostname) start $(date) $*"
T=$1; shift
case $T in
  psych) CELL=$1; EXP=$2; OR=$3; shift 3; python experiments/v3/diag/r240_r39_psych.py $CELL $EXP $OR "$@" ;;
  agg) python experiments/v3/diag/r240_r39_agg.py ;;
esac
echo "end $(date)"
