#!/bin/bash
# usage: r41_s0_submit.sh <g1|g2|agg> <seed|-> [--dependency=...]  -> prints job id
EX=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,walle,jill,gideon,chomps
cd /coc/flash10/ksingara3/Chunking-Cobweb
T=$1; S=$2; shift 2
mkdir -p logs/r41
sbatch -A overcap -p overcap --requeue --parsable --exclude=$EX -J r41s0_${T}_$S --cpus-per-task=2 --mem=16G --time=04:00:00 -o logs/r41/r41-s0-$T-$S.log "$@" logs/r41_s0_job.sh $T $S
