#!/bin/bash
cd /coc/flash10/ksingara3/Chunking-Cobweb/logs/r37
n=$(squeue -u ksingara3 -h -o "%j" | grep -c "^r37-")
free=$((40 - n)); [ $free -le 0 ] && { echo "queue full ($n)"; exit 0; }
head -n $free queue.txt > take.txt; tail -n +$((free+1)) queue.txt > q2.txt; mv q2.txt queue.txt
while read c a s e; do ./sub.sh $c-tn07-$a-$s 3:00:00 $c tn07 $a $s $e; done < take.txt | tr '\n' ' '
echo; echo "remaining $(wc -l < queue.txt)"
