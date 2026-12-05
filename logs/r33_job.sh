#!/bin/bash
# R33 job (copy of r32_job.sh, output root r33). usage: r32_job.sh <task: e1|gen2|gen1|parse|psych> <cell> <seed|-> [extra args]
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
export TRELLIS_CWP_BUILD=/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /coc/flash10/ksingara3/Chunking-Cobweb
T=$1; CELL=$2; S=$3; shift 3
R=${R33_ROOT:-experiments/v3/results/story_gen/r240/r33}
echo "host $(hostname) start $(date) $T $CELL $S $*"
case $T in
  e1) python experiments/v3/diag/r240_r32_e1.py $CELL $S "$@" ;;
  parse) python experiments/v3/diag/r240_r32_parse.py $CELL $S "$@" ;;
  psych) python experiments/v3/diag/r240_r32_psych.py $CELL "$@" ;;
  gen1|gen2)
    GR=${T#gen}; GR=g$GR; N=${1:-1000}
    D=$R/gen/${GR}_${CELL}_s${S}_n${N}; mkdir -p $D
    A='{"causal": 1, "units": "words", "new": true, "temp": 1.0, "edge": "exact", "wreach": 5, "wemit": "leaf", "pair": "gate"}'
    unset STORY_DIAG STORY_PAIRS STORY_LICENCE FILL_GAMMA FILL_BACKOFF STORY_BOUND STORY_BASE STORY_R204_REPLAY R214_LEVELS R214_WORDMAP R214_WORDTREE R233_FORCE R233_KW
    CFG="$(cat experiments/v3/results/story_gen/r214p01/cfg_w5.json)"
    if [ "$GR" = g2 ]; then export R233_GRAMMAR=g2 R240_MAXLEN=14; else unset R233_GRAMMAR; export R240_MAXLEN=8; fi
    if [ -f $D/.done ]; then echo skip; exit 0; fi
    if R32_CELL=$CELL R22_ARM=base STORY_DUMP=$D R22_STATS_DIR=$D python experiments/v3/diag/r240_r32_gen.py "$CFG" $S $N story "[$A]" story; then touch $D/.done; else echo FAILED; exit 1; fi ;;
esac
echo "end $(date)"
