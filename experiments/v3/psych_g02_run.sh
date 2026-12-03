#!/bin/bash
# usage: sbatch ... psych_g02_run.sh <exp> <arm> [n] [outdir]
cd /coc/flash10/ksingara3/Chunking-Cobweb
exec $HOME/flash/miniconda3/envs/trellis/bin/python experiments/v3/psych_g02.py --exp $1 --arm $2 ${3:+--n $3} ${4:+--out $4}
