#!/bin/bash
# R34 job. usage: r34_job.sh psych <cell> <outroot> i1 i2 ... | gen1 <cell> <seed> | identity <cell> <i>
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
export TRELLIS_CWP_BUILD=/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /coc/flash10/ksingara3/Chunking-Cobweb
T=$1; shift
R=experiments/v3/results/story_gen/r240/r34
echo "host $(hostname) start $(date) $T $*"
case $T in
  psych) CELL=$1; OR=$2; shift 2; python experiments/v3/diag/r240_r34_psych.py $CELL $OR "$@" ;;
  gen1)
    CELL=$1; S=$2; N=1000; GR=g1
    D=$R/gen/${GR}_${CELL}_s${S}_n${N}; mkdir -p $D
    A='{"causal": 1, "units": "words", "new": true, "temp": 1.0, "edge": "exact", "wreach": 5, "wemit": "leaf", "pair": "gate"}'
    unset STORY_DIAG STORY_PAIRS STORY_LICENCE FILL_GAMMA FILL_BACKOFF STORY_BOUND STORY_BASE STORY_R204_REPLAY R214_LEVELS R214_WORDMAP R214_WORDTREE R233_FORCE R233_KW
    CFG="$(cat experiments/v3/results/story_gen/r214p01/cfg_w5.json)"
    unset R233_GRAMMAR; export R240_MAXLEN=8
    if [ -f $D/.done ]; then echo skip; exit 0; fi
    if R32_CELL=$CELL R22_ARM=base STORY_DUMP=$D R22_STATS_DIR=$D python experiments/v3/diag/r240_r34_gen.py "$CFG" $S $N story "[$A]" story; then touch $D/.done; else echo FAILED; exit 1; fi ;;
esac
echo "end $(date)"
