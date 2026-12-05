#!/bin/bash
# usage: r40_submit.sh <task> <cell> <seed>   -> prints job id
EX=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,walle,jill,gideon,chomps
cd /coc/flash10/ksingara3/Chunking-Cobweb
T=$1; C=$2; S=$3; shift 3
sbatch -A overcap -p overcap --requeue --parsable --exclude=$EX -J r40_${T}_${C%-N0}_$S --cpus-per-task=2 --mem=16G --time=12:00:00 -o logs/r40/r40-$T-$C-$S.log logs/r40_job.sh $T $C $S "$@"
