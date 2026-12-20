#!/bin/bash
# var.sh NAME KW [opps] [n]: bench a MickBot variant on fixed seeds, print total wins
S=$(cd "$(dirname "$0")" && pwd); OUT=${MICK_OUT:-/tmp}
MICK_KW="$2" bash $S/ml.sh bench --opps ${3:-d72,d71,d66,r5,juke,jukehyb} --n ${4:-100} --procs 7 --start ${5:-100000} > $OUT/bench_$1.txt 2>&1
echo "== $1 $(python -c "
import json,sys
l=[x for x in open(sys.argv[1]) if x.startswith('BENCH ')][0]; d=json.loads(l[6:]); print(sum(v['win'] for v in d.values()), {k:v['win'] for k,v in d.items()})" $OUT/bench_$1.txt)"
