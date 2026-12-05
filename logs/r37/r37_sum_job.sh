#!/bin/bash
# usage: r37_sum_job.sh <config>   per-study summaries + psych2 copy for one config
export PATH=$HOME/flash/miniconda3/envs/trellis/bin:$PATH
cd /coc/flash10/ksingara3/Chunking-Cobweb
D=experiments/v3/results/story_gen/r240/r37/$1
for s in gg99 s01 tn07 rna13b g02; do
  echo "== $s"; python experiments/v3/psych_${s}_summary.py $D/$s > /dev/null 2>$D/$s/summary.err; echo "status $?"; tail -2 $D/$s/summary.err
done
python experiments/v3/diag/r240_r37_psych2_summary.py $D > /dev/null
echo "psych2 status $?"
