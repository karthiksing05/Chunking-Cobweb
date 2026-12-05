#!/bin/bash
# R41 Stage 0 job. usage: r41_s0_job.sh <g1|g2|agg> <seed|->
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
export TRELLIS_CWP_BUILD=/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /coc/flash10/ksingara3/Chunking-Cobweb
T=$1; S=$2
R=experiments/v3/results/story_gen/r240/r41/s0
mkdir -p $R
echo "host $(hostname) start $(date) $T $S"
case $T in
  g1|g2) python experiments/v3/diag/r240_r41_s0.py $T $S 1000 $R ;;
  agg) python experiments/v3/diag/r240_r41_s0_agg.py $R ;;
esac
rc=$?
echo "end $(date) rc $rc"
exit $rc
