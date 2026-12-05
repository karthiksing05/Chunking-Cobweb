#!/bin/bash
# usage: sub.sh <jobname> <time> <args...>
n=$1; t=$2; shift 2
sbatch -A overcap -p overcap --requeue --parsable --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,walle,jill,gideon,chomps \
  -J "r37-$n" -t $t --mem 8G -c 1 -o /coc/flash10/ksingara3/Chunking-Cobweb/logs/r37/%x_%j.out /coc/flash10/ksingara3/Chunking-Cobweb/logs/r37/r37_job.sh "$@"
